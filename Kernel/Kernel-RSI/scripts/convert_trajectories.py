"""Export SFT rows from a rollout archive or an existing SFT ledger."""

import argparse
from contextlib import nullcontext
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile


def rollout_rows(data, prompt, session_id):
    """Replay the recorded messages, starting a new sample at context compaction."""
    task_message = {"role": "user", "content": prompt, "content_mask": True}
    messages = [task_message]
    tools = {}
    calls = set()
    pending = set()
    segment = 0

    def row():
        if pending and (messages[-1]["role"] != "assistant"
                        or not pending.issubset({call["id"] for call in messages[-1].get("tool_calls", [])})):
            raise ValueError("A tool result is missing before the end of a rollout segment")
        return {"id": f"{session_id}:{segment}", "messages": messages, "tools": list(tools.values()),
                "metadata": {"session_id": session_id, "assistant_alignment": "rollout_events",
                             "segment_index": segment, "tool_schemas": "observed_names"}}

    for line in data.splitlines():
        event = json.loads(line)
        kind = event["type"]
        if kind == "system" and event.get("subtype") == "compact_boundary":
            if any(message["role"] == "assistant" for message in messages):
                yield row()
                segment += 1
            messages, tools, calls, pending = [task_message], {}, set(), set()
        if kind not in ("assistant", "user"):
            continue
        if event.get("parent_tool_use_id"):
            raise ValueError("Nested agent events require a separate transcript")
        content = event["message"]["content"]
        if isinstance(content, str) and kind == "user":
            content = [{"type": "text", "text": content}]
        if not isinstance(content, list):
            raise ValueError("Invalid rollout message content")
        if kind == "assistant":
            if messages[-1]["role"] != "assistant":
                if pending:
                    raise ValueError("A tool result is missing before the next assistant turn")
                messages.append({"role": "assistant"})
            assistant = messages[-1]
            for block in content:
                block_type = block["type"]
                if block_type in ("thinking", "text"):
                    field = "reasoning_content" if block_type == "thinking" else "content"
                    text = block[block_type]
                    if text:
                        assistant[field] = assistant[field] + "\n" + text if field in assistant else text
                    continue
                if block_type != "tool_use":
                    raise ValueError(f"Unsupported assistant rollout block: {block_type}")
                call_id, name, arguments = block["id"], block["name"], block["input"]
                if (not isinstance(call_id, str) or not call_id or call_id in calls
                        or not isinstance(name, str) or not name or not isinstance(arguments, dict)):
                    raise ValueError("Invalid or duplicate rollout tool call")
                calls.add(call_id)
                pending.add(call_id)
                assistant.setdefault("tool_calls", []).append({"id": call_id, "type": "function",
                    "function": {"name": name, "arguments": arguments}})
                tools.setdefault(name, {"type": "function", "function": {"name": name,
                    "parameters": {"type": "object", "additionalProperties": True}}})
        else:
            for block in content:
                block_type = block["type"]
                if block_type == "text":
                    if pending:
                        raise ValueError("A tool result is missing before the next user message")
                    messages.append({"role": "user", "content": block["text"], "content_mask": True})
                elif block_type == "tool_result":
                    call_id, result = block["tool_use_id"], block.get("content", "")
                    if call_id not in pending:
                        raise ValueError("Rollout tool result has no matching call")
                    pending.remove(call_id)
                    if isinstance(result, list) and all(item.get("type") == "text" for item in result):
                        result = "\n".join(item["text"] for item in result)
                    if not isinstance(result, str):
                        raise ValueError("Unsupported rollout tool result content")
                    messages.append({"role": "tool", "tool_call_id": call_id, "content": result,
                                     "content_mask": True})
                else:
                    raise ValueError(f"Unsupported user rollout block: {block_type}")
    if any(message["role"] == "assistant" for message in messages):
        yield row()


def convert(ledger, shards, output, outcome="all", expected_rows=None, expected_sessions=None,
            *, min_speedup=0.0, snapshot=False, tasks=None, tokenizer=None, limit=None):
    if type(min_speedup) not in (int, float) or not 0 <= min_speedup < math.inf:
        raise ValueError("--min-speedup must be a finite, non-negative number")
    if min_speedup > 0:
        if outcome == "incorrect":
            raise ValueError("A positive --min-speedup requires correct trajectories")
        outcome = "correct"
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    shards = shards.resolve(strict=True)
    encoder = None
    if tasks is not None:
        tasks = tasks.resolve(strict=True)
        index = ledger.read_bytes()
        index_digest = hashlib.sha256(index).hexdigest()
        source_manifest = json.loads((shards / "MANIFEST.json").read_bytes())
        if index_digest != source_manifest["index_sha256"]:
            raise ValueError("Rollout index digest differs from its manifest")
        if snapshot:
            if tokenizer is None:
                raise ValueError("--tokenizer is required for a rollout snapshot")
            tokenizer = tokenizer.resolve(strict=True)
            encoding_path = Path(__file__).resolve().parents[1] / "training/qwen36/prepare/encoding.py"
            spec = importlib.util.spec_from_file_location("rsi_encoding", encoding_path)
            encoder = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(encoder)
            encoder.initialize(tokenizer)
    output = output.absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to replace {output}")

    selected_correctness = {"correct": 1, "incorrect": 0, "all": None}[outcome]
    seen = set()
    rows = tokens = thinking = longest = 0
    counts = {"correct": 0, "incorrect": 0}
    dataset_digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".sft-") as temporary:
        stage = Path(temporary) / "export"
        stage.mkdir(mode=0o700)
        dataset_file = stage / "clean.sft.jsonl"
        dataset_file.touch(mode=0o600, exist_ok=False)
        selected_file = stage / "snapshot-ledger.jsonl"
        with (
            (io.BytesIO(index) if tasks is not None else ledger.open(encoding="utf-8")) as source,
            dataset_file.open("wb") as stream,
            (selected_file.open("w", encoding="utf-8") if snapshot else nullcontext()) as selected,
        ):
            for line in source:
                entry = json.loads(line)
                if tasks is not None:
                    task_id, number = entry["task_id"], entry["round"]
                    if (not isinstance(task_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", task_id)
                            or task_id in (".", "..") or type(number) is not int or number < 1):
                        raise ValueError("Invalid rollout task ID or round")
                    entry = {"session_id": f"{task_id}/round-{number:02d}", "task_id": task_id, "round": number,
                             "status": "format_passed", "file": entry["rollout_path"], "speedup": entry.get("speedup"),
                             "correctness": {"correct": 1, "incorrect": 0}[entry["outcome"]],
                             "rollout_sha256": entry["sha256"], "rollout_bytes": entry["bytes"]}
                if entry["status"] != "format_passed":
                    continue
                session_id = entry["session_id"]
                correctness = entry["correctness"]
                if type(correctness) is not int or correctness not in (0, 1):
                    raise ValueError(f"Invalid correctness label for {session_id}")
                if selected_correctness is not None and correctness != selected_correctness:
                    continue
                if min_speedup > 0:
                    speedup = entry.get("speedup")
                    if type(speedup) not in (int, float) or not min_speedup < speedup < math.inf:
                        continue
                if session_id in seen:
                    raise ValueError(f"Duplicate selection for {session_id}")

                shard_root = shards
                if entry.get("shard"):
                    shard = Path(entry["shard"])
                    if shard.is_absolute() or len(shard.parts) != 1 or shard.name in ("", ".", ".."):
                        raise ValueError(f"Invalid shard for {session_id}")
                    shard_root = (shards / shard).resolve(strict=True)
                    if not shard_root.is_relative_to(shards):
                        raise ValueError("Shard leaves the export directory")
                relative_file = Path(entry["file"])
                if relative_file.is_absolute() or ".." in relative_file.parts:
                    raise ValueError(f"Invalid file path for {session_id}")
                canonical_file = (shard_root / relative_file).resolve(strict=True)
                if not canonical_file.is_relative_to(shard_root):
                    raise ValueError(f"File leaves shard directory for {session_id}")
                data = canonical_file.read_bytes()
                if tasks is not None:
                    if (not canonical_file.is_relative_to(shards / "rollouts") or len(data) != entry["rollout_bytes"]
                            or hashlib.sha256(data).hexdigest() != entry["rollout_sha256"]):
                        raise ValueError(f"Rollout file differs from its index for {session_id}")
                    prompt_path = (tasks / entry["task_id"] / "instruction.md").resolve(strict=True)
                    if not prompt_path.is_relative_to(tasks):
                        raise ValueError("Task instruction leaves the dataset directory")
                    prompt = prompt_path.read_text(encoding="utf-8")
                    try:
                        converted = list(rollout_rows(data, prompt, session_id))
                    except (ValueError, KeyError, TypeError) as error:
                        raise ValueError(f"Cannot convert rollout {session_id}: {error}") from error
                    if not converted:
                        raise ValueError(f"No assistant turns in rollout {session_id}")
                    data = "".join(json.dumps(item, ensure_ascii=True, allow_nan=False) + "\n"
                                   for item in converted).encode()
                    entry.update(rows=len(converted), canonical_sha256=hashlib.sha256(data).hexdigest())
                    if encoder is not None:
                        token_lengths, thinking_counts = [], []
                        for item in converted:
                            ids, _, details = encoder.encode(encoder.canonical(item))
                            token_lengths.append(len(ids))
                            thinking_counts.append(details["thinking_supervised_tokens"])
                        entry.update(max_row_tokens=max(token_lengths), tokens=sum(token_lengths),
                                     thinking_supervised_tokens=sum(thinking_counts))
                digest = entry.get("canonical_sha256")
                if (snapshot or digest is not None) and hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"Canonical shard digest mismatch for {session_id}")
                count = entry["rows"]
                if type(count) is not int or count < 1 or not data.endswith(b"\n") or data.count(b"\n") != count:
                    raise ValueError(f"Unexpected canonical row count for {session_id}")
                stream.write(data)
                rows += count
                seen.add(session_id)

                if selected is not None:
                    size, total, supervised = (entry[key] for key in
                                               ("max_row_tokens", "tokens", "thinking_supervised_tokens"))
                    if (any(type(value) is not int for value in (size, total, supervised))
                            or not 0 < size <= total or not 0 <= supervised <= total
                            or (tasks is None and supervised == 0)):
                        raise ValueError(f"Invalid token counts for {session_id}")
                    tokens += total
                    thinking += supervised
                    longest = max(longest, size)
                    counts["correct" if correctness else "incorrect"] += 1
                    dataset_digest.update(data)
                    selected.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
                if limit is not None and len(seen) >= limit:
                    break

            if not seen:
                raise ValueError("No eligible trajectories matched the selection")
            if expected_rows is not None and rows != expected_rows:
                raise ValueError(f"Expected {expected_rows} rows, got {rows}")
            if expected_sessions is not None and len(seen) != expected_sessions:
                raise ValueError(f"Expected {expected_sessions} sessions, got {len(seen)}")
            stream.flush()
            os.fsync(stream.fileno())
        if snapshot:
            manifest = {
                "target_model": "Qwen3.6-35B-A3B", "sessions": len(seen), "rows": rows,
                "max_row_tokens": longest, "tokens": tokens, "thinking_supervised_tokens": thinking,
                "outcomes": counts, "training_submitted": False, "sha256": dataset_digest.hexdigest(),
                "selection": {"outcome": outcome, "min_speedup": min_speedup},
                "selected_ledger_sha256": hashlib.sha256(selected_file.read_bytes()).hexdigest(),
            }
            if tasks is not None:
                manifest.update(source_format="rollout", source_index_sha256=index_digest,
                                tokenizer_sha256=hashlib.sha256((tokenizer / "tokenizer.json").read_bytes()).hexdigest(),
                                chat_template_sha256=hashlib.sha256((tokenizer / "chat_template.jinja").read_bytes()).hexdigest())
            (stage / "DATASET_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
            stage.rename(output)
        else:
            os.link(dataset_file, output)
    return len(seen), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ledger", type=Path, help="Ordered JSONL ledger of existing SFT files")
    source.add_argument("--rollouts", type=Path, help="Archive directory containing INDEX.jsonl and rollouts/")
    parser.add_argument("--shards", type=Path, help="Root directory of the per-session SFT files in --ledger")
    parser.add_argument("--tasks", type=Path, help="Task directory supplying instruction.md for rollout export")
    parser.add_argument("--tokenizer", type=Path, help="Qwen tokenizer directory for a rollout training snapshot")
    parser.add_argument("--limit", type=int, help="Export at most this many matching sessions")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output", type=Path, help="Path for a new JSONL file")
    destination.add_argument("--snapshot", type=Path, help="Directory for a complete training snapshot")
    parser.add_argument("--outcome", choices=("correct", "incorrect", "all"), default="all")
    parser.add_argument("--min-speedup", type=float, default=0.0,
                        help="Positive values select correct trajectories with measured speedup strictly above this value. "
                             "Zero disables speedup filtering (default).")
    parser.add_argument("--expected-rows", type=int)
    parser.add_argument("--expected-sessions", type=int)
    args = parser.parse_args()
    if args.rollouts is not None:
        if args.tasks is None or args.shards is not None:
            parser.error("--rollouts requires --tasks and supplies its own data directory")
        ledger, shards = args.rollouts / "INDEX.jsonl", args.rollouts
    else:
        if args.shards is None or args.tasks is not None or args.tokenizer is not None:
            parser.error("--ledger requires --shards. --tasks and --tokenizer apply to --rollouts.")
        ledger, shards = args.ledger, args.shards
    output = args.snapshot or args.output
    try:
        sessions, rows = convert(ledger, shards, output, args.outcome, args.expected_rows, args.expected_sessions,
                                 min_speedup=args.min_speedup, snapshot=args.snapshot is not None,
                                 tasks=args.tasks, tokenizer=args.tokenizer, limit=args.limit)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({"sessions": sessions, "rows": rows, "output": str(output)}))


if __name__ == "__main__":
    main()

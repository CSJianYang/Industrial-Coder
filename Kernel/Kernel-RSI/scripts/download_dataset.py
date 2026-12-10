"""Download the readable HF release and reconstruct the native task/rollout layout."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tempfile


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def restore_event(event):
    """Restore every original JSON value, including tool blocks and metadata."""
    original = json.loads(event["metadata"])
    field = event["content_field"]
    if field:
        if event["content_format"] not in ("text", "json"):
            raise ValueError("Unknown content format")
        value = event["content"] if event["content_format"] == "text" else json.loads(event["content"])
        if field == "message.content":
            original["message"]["content"] = value
        elif field == "result":
            original[field] = value
        else:
            raise ValueError("Unknown content field")
    return original


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("Unsafe instance ID")
    return value


def materialize(source, output):
    manifest = json.loads((source / "MANIFEST.json").read_text(encoding="utf-8"))
    if manifest["format"] != "kernel-rsi-readable-v1":
        raise ValueError("Unsupported dataset format")
    for name in ("rollouts.jsonl", "instance/instances.jsonl"):
        record = manifest["files"][name]
        path = source / name
        if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"Dataset checksum mismatch: {name}")
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to replace {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".kernel-rsi-", dir=output.parent) as tmp:
        stage = Path(tmp) / "data"
        tasks = stage / "tasks/seed-tasks"
        archive = stage / ".trajectories/seed-trajectory"
        tasks.mkdir(parents=True)
        archive.mkdir(parents=True)
        task_index, expected_counts = [], {}
        with (source / "instance/instances.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                task_id = safe_id(row["instance_id"])
                if task_id in expected_counts:
                    raise ValueError("Duplicate instance")
                expected_counts[task_id] = row["rollout_count"]
                task = tasks / task_id
                (task / "environment").mkdir(parents=True)
                for name, field in (("instruction.md", "instruction"), ("task.toml", "task_toml"),
                                    ("environment/Dockerfile", "dockerfile")):
                    (task / name).write_bytes(row[field].encode("utf-8"))
                if digest(task / "instruction.md") != row["instruction_sha256"]:
                    raise ValueError("Instruction checksum mismatch")
                task_index.append(dict(task_id=task_id, operator=row["operator"],
                                       instruction_sha256=row["instruction_sha256"]))
        (tasks / "INDEX.json").write_text(json.dumps(task_index, indent=2) + "\n", encoding="utf-8")
        counts, outcomes, seen = Counter(), Counter(), set()
        event_count = 0
        with (source / "rollouts.jsonl").open(encoding="utf-8") as stream, \
                (archive / "INDEX.jsonl").open("w", encoding="utf-8", newline="\n") as index:
            for line in stream:
                row = json.loads(line)
                task_id, round_id = safe_id(row["instance_id"]), row["round"]
                if task_id not in expected_counts or type(round_id) is not int or round_id < 1:
                    raise ValueError("Invalid rollout instance or round")
                if (task_id, round_id) in seen:
                    raise ValueError("Duplicate rollout")
                seen.add((task_id, round_id))
                relative = f"rollouts/{task_id}/round-{round_id:02d}.jsonl"
                path = archive / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                data = "".join(json.dumps(restore_event(e), ensure_ascii=False,
                                          separators=(",", ":"), allow_nan=False) + "\n"
                               for e in row["events"]).encode("utf-8")
                path.write_bytes(data)
                index.write(json.dumps(dict(task_id=task_id, round=round_id,
                    outcome=row["outcome"], speedup=row["speedup"], rollout_path=relative,
                    bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                    source_sha256=row["source_sha256"])) + "\n")
                counts[task_id] += 1
                outcomes[row["outcome"]] += 1
                event_count += len(row["events"])
        if (len(task_index) != manifest["instances"] or len(seen) != manifest["rollouts"]
                or event_count != manifest["events"] or dict(outcomes) != manifest["outcomes"]
                or any(counts[k] != v for k, v in expected_counts.items())):
            raise ValueError("Dataset counts or instance links differ from manifest")
        native = dict(manifest, index_sha256=digest(archive / "INDEX.jsonl"),
                      storage="independent_files", format="reconstructed-rollout-jsonl")
        (archive / "MANIFEST.json").write_text(json.dumps(native, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    print(f"Reconstructed {len(seen)} rollouts and {len(task_index)} instances in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="Multilingual-Multimodal-NLP/Kernel-RSI")
    parser.add_argument("--revision", default="main", help="HF commit/tag; resolved once before download")
    parser.add_argument("--source", type=Path, help="Use an already downloaded dataset directory")
    parser.add_argument("--output", type=Path, default=Path("data"), help="New output directory")
    args = parser.parse_args()
    source = args.source
    if source is None:
        from huggingface_hub import HfApi, snapshot_download
        revision = HfApi().repo_info(args.repo, repo_type="dataset", revision=args.revision).sha
        print(f"Downloading {args.repo}@{revision}")
        source = Path(snapshot_download(args.repo, repo_type="dataset", revision=revision,
            allow_patterns=["MANIFEST.json", "rollouts.jsonl", "instance/instances.jsonl", "LICENSE"]))
    materialize(source, args.output)


if __name__ == "__main__":
    main()

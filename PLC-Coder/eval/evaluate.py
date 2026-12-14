"""Evaluate ST predictions under strict DUT and/or entry-bound scoring modes."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
from typing import Any

from .runtime import evaluate_task, validate_task


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def aggregate_mode(
    tasks: list[dict[str, Any]],
    results: list[dict[str, Any]],
    predictions_count: int,
    mode: str,
) -> dict[str, Any]:
    """Compute aggregate metrics for strict or entry_bound results."""
    n = len(tasks)
    compile_pass = sum(1 for r in results if r["compiled"])
    all_pass = sum(1 for r in results if r["passed"])
    mean_score = sum(r["execution_score"] for r in results) / n if n else 0.0

    summary: dict[str, Any] = {
        "tasks": n,
        "predictions": predictions_count,
        "missing_predictions": n - predictions_count,
        "compile_pass": compile_pass,
        "compile_pass_rate": compile_pass / n if n else 0.0,
        "all_scenarios_pass": all_pass,
        "all_scenarios_pass_rate": all_pass / n if n else 0.0,
        "mean_scenario_score": mean_score,
    }
    if mode == "entry_bound":
        summary["adapted_entries"] = sum(
            1 for r in results if r.get("entry_binding", {}).get("adapted")
        )

    if tasks and all(isinstance(t.get("provenance"), dict) and "family" in t["provenance"] for t in tasks):
        by_family: dict[str, list[float]] = {}
        for task, res in zip(tasks, results):
            fam = task["provenance"]["family"]
            by_family.setdefault(fam, []).append(res["execution_score"])
        family_scores = {fam: sum(vals) / len(vals) for fam, vals in sorted(by_family.items())}
        summary["family_scores"] = family_scores
        summary["family_macro_score"] = sum(family_scores.values()) / len(family_scores)

    versions = {t.get("version") for t in tasks}
    if {"1.0", "5.0"} <= versions:
        orig = [r for t, r in zip(tasks, results) if t.get("version") == "1.0"]
        syn = [r for t, r in zip(tasks, results) if t.get("version") == "5.0"]
        summary["subgroup_scores"] = {
            "original_13": {
                "tasks": len(orig),
                "mean_scenario_score": sum(r["execution_score"] for r in orig) / len(orig),
                "compile_pass": sum(1 for r in orig if r["compiled"]),
                "all_scenarios_pass": sum(1 for r in orig if r["passed"]),
            },
            "synthetic_987": {
                "tasks": len(syn),
                "mean_scenario_score": sum(r["execution_score"] for r in syn) / len(syn),
                "compile_pass": sum(1 for r in syn if r["compiled"]),
                "all_scenarios_pass": sum(1 for r in syn if r["passed"]),
            },
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PLC Structured Text predictions.")
    parser.add_argument("--eval", type=Path, required=True, help="Path to *_eval.jsonl")
    parser.add_argument("--predictions", type=Path, required=True, help="Path to predictions.jsonl ({id, code})")
    parser.add_argument(
        "--mode",
        choices=("strict", "entry_bound", "both"),
        default="both",
        help="Evaluation mode: strict (DUT required), entry_bound (sole FB name), or both.",
    )
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON report path")
    parser.add_argument("--matiec-dir", type=Path, default=None, help="Path to built MatIEC directory")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")

    tasks = load_jsonl(args.eval)
    if not tasks:
        raise ValueError(f"No tasks found in {args.eval}")
    task_ids = [t["id"] for t in tasks]
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("Duplicate task IDs in evaluation file")
    for task in tasks:
        validate_task(task)

    preds: dict[str, str] = {}
    for row in load_jsonl(args.predictions):
        uid = row.get("id")
        code = row.get("code")
        if not isinstance(uid, str) or not isinstance(code, str):
            raise ValueError("Each prediction row must have string 'id' and 'code'")
        if uid in preds:
            raise ValueError(f"Duplicate prediction ID: {uid}")
        preds[uid] = code

    unknown_ids = set(preds) - set(task_ids)
    if unknown_ids:
        raise ValueError(f"Unknown prediction IDs: {sorted(unknown_ids)[:5]}")

    modes = ("strict", "entry_bound") if args.mode == "both" else (args.mode,)
    report: dict[str, Any] = {
        "eval_file": str(args.eval),
        "predictions_file": str(args.predictions),
        "modes": list(modes),
    }

    for mode in modes:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(
                pool.map(
                    lambda t: evaluate_task(
                        t, preds.get(t["id"], ""), mode=mode, matiec_dir=args.matiec_dir
                    ),
                    tasks,
                )
            )
        report[mode] = aggregate_mode(tasks, results, len(preds), mode) | {"results": results}

    printable = {
        k: ({sk: sv for sk, sv in v.items() if sk != "results"} if isinstance(v, dict) else v)
        for k, v in report.items()
    }
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(printable, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Verify all 150 challenge references pass, 520 compile-valid mutants fail, and 15 entry-binding controls pass."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
from typing import Any

from .evaluate import load_jsonl
from .runtime import evaluate_task


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify PLC-Bench challenge references and logic mutants.")
    parser.add_argument("--eval", type=Path, default=Path("data/challenge_eval.jsonl"))
    parser.add_argument("--references", type=Path, default=Path("data/challenge_references.jsonl"))
    parser.add_argument("--mutants", type=Path, default=Path("data/challenge_mutants.jsonl"))
    parser.add_argument("--matiec-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    tasks = load_jsonl(args.eval)
    task_by_id = {t["id"]: t for t in tasks}
    refs = load_jsonl(args.references)
    mutants = load_jsonl(args.mutants)

    assert len(tasks) == len(refs) == 150, (len(tasks), len(refs))
    assert len(mutants) == 520, len(mutants)
    assert {r["id"] for r in refs} == set(task_by_id)
    assert {m["id"] for m in mutants} == set(task_by_id)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        ref_results = list(
            pool.map(
                lambda r: evaluate_task(
                    task_by_id[r["id"]], r["code"], mode="strict", matiec_dir=args.matiec_dir
                ),
                refs,
            )
        )
        mut_results = list(
            pool.map(
                lambda m: (
                    m,
                    evaluate_task(
                        task_by_id[m["id"]], m["code"], mode="strict", matiec_dir=args.matiec_dir
                    ),
                ),
                mutants,
            )
        )

    for res in ref_results:
        assert res["compiled"] and res["passed"], f"Reference failed: {res}"

    for mut, res in mut_results:
        assert res["compiled"], f"Mutant failed to compile: {mut['id']} {mut['name']} -> {res}"
        assert not res["passed"], f"Mutant unexpectedly passed all tests: {mut['id']} {mut['name']}"

    # 15-family protocol control: renaming FUNCTION_BLOCK DUT fails strict, passes entry_bound, and rejects renamed mutant.
    ref_by_id = {r["id"]: r["code"] for r in refs}
    first_mutant_by_id: dict[str, dict[str, Any]] = {}
    for mut in mutants:
        first_mutant_by_id.setdefault(mut["id"], mut)

    family_rep: dict[str, dict[str, Any]] = {}
    for task in tasks:
        family_rep.setdefault(task["provenance"]["family"], task)
    assert len(family_rep) == 15

    protocol_checks: list[dict[str, Any]] = []
    for family, task in sorted(family_rep.items()):
        tid = task["id"]
        renamed_ref = ref_by_id[tid].replace("FUNCTION_BLOCK DUT", "FUNCTION_BLOCK ControllerUnit", 1)
        strict_res = evaluate_task(task, renamed_ref, mode="strict", matiec_dir=args.matiec_dir)
        assert not strict_res["passed"], f"Renamed reference unexpectedly passed strict mode: {tid}"
        bound_res = evaluate_task(task, renamed_ref, mode="entry_bound", matiec_dir=args.matiec_dir)
        assert bound_res["passed"] and bound_res["entry_binding"]["adapted"], (
            f"Renamed reference failed entry_bound mode: {tid} -> {bound_res}"
        )

        renamed_mut = first_mutant_by_id[tid]["code"].replace(
            "FUNCTION_BLOCK DUT", "FUNCTION_BLOCK ControllerUnit", 1
        )
        mut_bound = evaluate_task(task, renamed_mut, mode="entry_bound", matiec_dir=args.matiec_dir)
        assert mut_bound["compiled"] and not mut_bound["passed"], (
            f"Renamed mutant failed protocol check: {tid} -> {mut_bound}"
        )
        protocol_checks.append(
            {
                "family": family,
                "task_id": tid,
                "strict_rejected": True,
                "entry_bound_passed": True,
                "renamed_mutant_detected": True,
            }
        )

    summary = {
        "references_total": len(ref_results),
        "references_passed": sum(1 for r in ref_results if r["passed"]),
        "mutants_total": len(mut_results),
        "mutants_compiled": sum(1 for _, r in mut_results if r["compiled"]),
        "mutants_detected": sum(1 for _, r in mut_results if r["compiled"] and not r["passed"]),
        "protocol_controls_passed": len(protocol_checks),
        "protocol_checks": protocol_checks,
    }
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "protocol_checks"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

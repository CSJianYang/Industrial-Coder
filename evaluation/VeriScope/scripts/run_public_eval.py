#!/usr/bin/env python3
"""Public VeriScope evaluator.

The default ``layout`` mode validates released task bundles and prediction
coverage. The optional ``functional`` mode additionally compiles and simulates
provided RTL completions with Icarus Verilog and each bundle's public
``testbench.v``.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import yaml


REQUIRED_FILES = {"problem.md", "config.yaml", "testbench.v"}


def collect_problem_dirs(root: Path, max_problems: int | None = None) -> list[Path]:
    problem_dirs = sorted(path.parent for path in root.glob("**/config.yaml"))
    if max_problems is not None:
        problem_dirs = problem_dirs[:max_problems]
    return problem_dirs


def load_bundle(problem_dir: Path) -> dict[str, Any]:
    config_path = problem_dir / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    files = {p.name for p in problem_dir.iterdir() if p.is_file()}
    rel_level = problem_dir.parent.name
    return {
        "problem_id": str(config.get("problem_id", problem_dir.name)),
        "bundle_id": problem_dir.name,
        "level": config.get("level", rel_level),
        "release_level": rel_level,
        "title": config.get("title", problem_dir.name),
        "module_name": config.get("module_name"),
        "path": str(problem_dir),
        "missing": sorted(REQUIRED_FILES - files),
        "testbench": (problem_dir / "testbench.v").read_text(encoding="utf-8"),
    }


def load_predictions(path: Path) -> dict[str, dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise SystemExit("Predictions must be a JSON list of objects.")
    predictions: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        pid = str(row.get("problem_id", "")).strip()
        if not pid:
            continue
        predictions[pid] = row
    return predictions


def code_from_prediction(row: dict[str, Any] | None) -> str:
    if not row:
        return ""
    for key in ("completion", "generated_code", "code", "rtl"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def parse_test_counts(stdout: str) -> tuple[int | None, int | None]:
    pass_match = re.search(r"\bPASS:\s*(\d+)", stdout)
    fail_match = re.search(r"\bFAIL:\s*(\d+)", stdout)
    if not pass_match or not fail_match:
        return None, None
    return int(pass_match.group(1)), int(fail_match.group(1))


def run_functional(code: str, testbench: str, timeout: int) -> dict[str, Any]:
    if not shutil.which("iverilog") or not shutil.which("vvp"):
        raise SystemExit("Functional mode requires Icarus Verilog: install `iverilog` and `vvp`.")
    with tempfile.TemporaryDirectory(prefix="veriscope_eval_") as tmp:
        work = Path(tmp)
        (work / "design.v").write_text(code, encoding="utf-8")
        (work / "testbench.v").write_text(testbench, encoding="utf-8")
        compile_cmd = ["iverilog", "-g2012", "-o", "sim.out", "design.v", "testbench.v"]
        compile_run = subprocess.run(
            compile_cmd,
            cwd=work,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        if compile_run.returncode != 0:
            return {
                "compilation_success": False,
                "simulation_success": False,
                "tests_passed": None,
                "tests_total": None,
                "functional_score": 0.0,
                "stdout": compile_run.stdout,
                "stderr": compile_run.stderr,
            }
        sim_run = subprocess.run(
            ["vvp", "sim.out"],
            cwd=work,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        stdout = sim_run.stdout
        passed, failed = parse_test_counts(stdout)
        total = None if passed is None or failed is None else passed + failed
        score = 100.0 if "TEST PASSED" in stdout else 0.0
        if total:
            score = round(100.0 * passed / total, 2)
        return {
            "compilation_success": True,
            "simulation_success": "TEST PASSED" in stdout,
            "tests_passed": passed,
            "tests_total": total,
            "functional_score": score,
            "stdout": stdout,
            "stderr": sim_run.stderr,
        }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if not args.problems.exists():
        raise SystemExit(f"Missing problems directory: {args.problems}")
    if not args.predictions.exists():
        raise SystemExit(f"Missing predictions file: {args.predictions}")

    bundles = [load_bundle(path) for path in collect_problem_dirs(args.problems, args.max_problems)]
    predictions = load_predictions(args.predictions)
    prediction_keys = set(predictions)
    bundle_keys = {row["problem_id"] for row in bundles} | {row["bundle_id"] for row in bundles}
    invalid = [row for row in bundles if row["missing"]]
    unmatched_predictions = sorted(prediction_keys - bundle_keys)

    problem_results: list[dict[str, Any]] = []
    missing_prediction_count = 0
    compile_ok = 0
    sim_ok = 0
    score_sum = 0.0

    for bundle in bundles:
        prediction = predictions.get(bundle["problem_id"]) or predictions.get(bundle["bundle_id"])
        code = code_from_prediction(prediction)
        result = {
            "problem_id": bundle["problem_id"],
            "bundle_id": bundle["bundle_id"],
            "level": bundle["level"],
            "title": bundle["title"],
            "has_prediction": bool(code),
            "missing_files": bundle["missing"],
        }
        if not code:
            missing_prediction_count += 1
        if args.mode == "functional" and code and not bundle["missing"]:
            functional = run_functional(code, bundle["testbench"], args.timeout)
            result.update(functional)
            compile_ok += int(functional["compilation_success"])
            sim_ok += int(functional["simulation_success"])
            score_sum += float(functional["functional_score"])
        problem_results.append(result)

    total = len(bundles)
    summary = {
        "mode": args.mode,
        "problem_root": str(args.problems),
        "prediction_file": str(args.predictions),
        "bundle_count": total,
        "invalid_bundle_count": len(invalid),
        "prediction_count": len(predictions),
        "missing_prediction_count": missing_prediction_count,
        "unmatched_prediction_count": len(unmatched_predictions),
        "status": "ok" if not invalid and not unmatched_predictions else "needs_attention",
    }
    if args.mode == "functional" and total:
        summary.update(
            {
                "compilation_pass_rate": round(100.0 * compile_ok / total, 2),
                "simulation_pass_rate": round(100.0 * sim_ok / total, 2),
                "average_functional_score": round(score_sum / total, 2),
            }
        )

    return {
        "summary": summary,
        "invalid_bundles": invalid[:50],
        "unmatched_predictions": unmatched_predictions[:50],
        "problem_results": problem_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problems", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", default="layout", choices=["layout", "functional"])
    parser.add_argument("--max-problems", type=int)
    parser.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args()

    payload = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()

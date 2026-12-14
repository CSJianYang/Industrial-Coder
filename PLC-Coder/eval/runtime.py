"""Standalone MatIEC -> C -> GCC runtime for IEC 61131-3 Structured Text evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

TYPES = {
    "BOOL",
    "SINT",
    "USINT",
    "BYTE",
    "INT",
    "UINT",
    "WORD",
    "DINT",
    "UDINT",
    "DWORD",
    "REAL",
    "LREAL",
    "TIME",
}

BOUNDS = {
    "SINT": (-128, 127),
    "USINT": (0, 255),
    "BYTE": (0, 255),
    "INT": (-32768, 32767),
    "UINT": (0, 65535),
    "WORD": (0, 65535),
    "DINT": (-2147483648, 2147483647),
    "UDINT": (0, 4294967295),
    "DWORD": (0, 4294967295),
}


def resolve_matiec_dir(matiec_dir: str | Path | None = None) -> Path:
    """Resolve and verify the MatIEC installation directory."""
    if matiec_dir is not None:
        candidate = Path(matiec_dir)
    elif os.environ.get("MATIEC_DIR"):
        candidate = Path(os.environ["MATIEC_DIR"])
    else:
        candidate = Path(__file__).resolve().parents[1] / ".tools" / "matiec"
    candidate = candidate.resolve()
    if not (candidate / "iec2c").is_file() or not (candidate / "lib" / "C").is_dir():
        raise FileNotFoundError(
            f"MatIEC binaries not found at {candidate}. "
            "Run bash eval/bootstrap_matiec.sh or pass --matiec-dir / set MATIEC_DIR."
        )
    return candidate


def extract_st(text: str) -> str:
    """Extract Structured Text from a single outer markdown code fence when present."""
    stripped = text.strip()
    match = re.fullmatch(
        r"```(?:st|iecst|structuredtext|iec61131-3)?\s*\n(.*?)\n```",
        stripped,
        re.S | re.I,
    )
    return match.group(1) if match else stripped


def strip_line_comments(code: str) -> str:
    """Strip // line comments while preserving newlines, (* *) block comments, and quoted strings."""
    out: list[str] = []
    i = 0
    quote: str | None = None
    depth = 0
    n = len(code)
    while i < n:
        pair = code[i : i + 2]
        ch = code[i]
        if depth:
            if pair == "(*":
                depth += 1
                out.append(pair)
                i += 2
                continue
            if pair == "*)":
                depth -= 1
                out.append(pair)
                i += 2
                continue
        elif quote:
            if ch == "$" and i + 1 < n:
                out.append(code[i : i + 2])
                i += 2
                continue
            if ch == quote:
                if i + 1 < n and code[i + 1] == quote:
                    out.append(pair)
                    i += 2
                    continue
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif pair == "(*":
            depth = 1
            out.append(pair)
            i += 2
            continue
        elif pair == "//":
            end = code.find("\n", i)
            if end < 0:
                break
            i = end
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def block_names(code: str) -> list[str]:
    """Return top-level FUNCTION_BLOCK names after masking comments and string literals."""
    no_line = strip_line_comments(code)
    clean: list[str] = []
    i = 0
    depth = 0
    quote: str | None = None
    n = len(no_line)
    while i < n:
        pair = no_line[i : i + 2]
        ch = no_line[i]
        if depth:
            if pair == "(*":
                depth += 1
                i += 2
                continue
            if pair == "*)":
                depth -= 1
                i += 2
                continue
            clean.append("\n" if ch == "\n" else " ")
        elif quote:
            if ch == "$" and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                if i + 1 < n and no_line[i + 1] == quote:
                    i += 2
                    continue
                quote = None
            clean.append(" ")
        elif pair == "(*":
            depth = 1
            clean.append(" ")
            i += 2
            continue
        elif ch in ("'", '"'):
            quote = ch
            clean.append(" ")
        else:
            clean.append(ch)
        i += 1
    return re.findall(r"\bFUNCTION_BLOCK\s+([A-Za-z][A-Za-z0-9_]*)", "".join(clean), re.I)


def source_guard(code: str) -> str | None:
    """Reject empty, oversized, or C-pragma/preprocessor-embedded submissions."""
    if not isinstance(code, str) or not code.strip() or len(code) > 100000:
        return "empty or oversized ST source"
    if (
        "{" in code
        or "}" in code
        or "\x00" in code
        or re.search(r"^\s*#\s*(?:include|define)", code, re.M)
    ):
        return "native-code pragmas/preprocessor directives are outside this benchmark"
    return None


def declaration(field_spec: dict[str, Any]) -> str:
    """Render an IEC 61131-3 variable declaration line."""
    typ = field_spec["type"]
    if field_spec.get("length"):
        lower = field_spec.get("lower", 0)
        upper = lower + field_spec["length"] - 1
        typ = f"ARRAY[{lower}..{upper}] OF {typ}"
    return f"{field_spec['name']}: {typ};"


def fields(interface: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Validate and expand scalar and 1D-array interface fields."""
    if set(interface) != {"inputs", "outputs"}:
        raise ValueError("interface keys must be {'inputs', 'outputs'}")
    result: dict[str, list[dict[str, Any]]] = {}
    seen: set[str] = set()
    for mode in ("inputs", "outputs"):
        items = interface[mode]
        if not isinstance(items, list) or not items:
            raise ValueError(f"nonempty {mode} required")
        expanded: list[dict[str, Any]] = []
        for item in items:
            if (
                not isinstance(item, dict)
                or set(item) - {"name", "type", "length", "lower"}
                or not {"name", "type"} <= set(item)
            ):
                raise ValueError("invalid interface field schema")
            name = item["name"]
            typ = item["type"]
            if (
                not isinstance(name, str)
                or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name)
                or name.upper() in seen
                or typ not in TYPES
            ):
                raise ValueError(f"invalid or duplicate interface field: {name!r}")
            seen.add(name.upper())
            length = item.get("length")
            lower = item.get("lower", 0)
            if length is not None and (
                type(length) is not int or not 1 <= length <= 128 or type(lower) is not int
            ):
                raise ValueError("invalid array bounds")
            for index in range(length or 1):
                expanded.append(
                    {
                        "name": name,
                        "type": typ,
                        "index": index if length else None,
                        "suffix": f".table[{index}].value" if length else "",
                    }
                )
        if len(expanded) > 256:
            raise ValueError("interface too large")
        result[mode] = expanded
    return result


def signature_matches(code: str, interface: dict[str, Any]) -> bool:
    """Verify exact VAR_INPUT and VAR_OUTPUT names, types, and array bounds."""
    stripped = strip_line_comments(code)
    stripped = re.sub(r"\(\*.*?\*\)", "", stripped, flags=re.S)
    for mode in ("inputs", "outputs"):
        tag = "INPUT" if mode == "inputs" else "OUTPUT"
        blocks = re.findall(rf"\bVAR_{tag}\b(.*?)END_VAR", stripped, re.S | re.I)
        if len(blocks) != 1:
            return False
        got: dict[str, str] = {}
        for decl in blocks[0].split(";"):
            if not decl.strip():
                continue
            if ":" not in decl:
                return False
            names, typ = decl.split(":", 1)
            typ = typ.split(":=")[0]
            typ = re.sub(r"\s+", "", typ).upper()
            for name in names.split(","):
                got[name.strip().upper()] = typ
        expected = {
            v["name"].upper(): re.sub(
                r"\s+", "", declaration(v).split(":", 1)[1].rstrip(";")
            ).upper()
            for v in interface[mode]
        }
        if got != expected:
            return False
    return True


def number(value: Any, typ: str) -> float:
    """Validate and convert a scalar IEC test value to float."""
    if not isinstance(value, (int, float, bool)) or not math.isfinite(value):
        raise ValueError("nonfinite numeric value")
    if typ == "BOOL" and value not in (0, 1, False, True):
        raise ValueError("invalid BOOL value")
    if typ in BOUNDS and (value != int(value) or not BOUNDS[typ][0] <= value <= BOUNDS[typ][1]):
        raise ValueError(f"out-of-type value {value} for {typ}")
    if typ == "TIME" and (value != int(value) or abs(value) > 2147483647):
        raise ValueError("TIME uses integer milliseconds within 32-bit signed range")
    return float(value)


def flat_values(data: dict[str, Any], field_list: list[dict[str, Any]]) -> list[float]:
    """Flatten scalar and array step values into the C harness input/output order."""
    names = {v["name"] for v in field_list}
    if set(data) != names:
        raise ValueError("missing or extra interface values in step")
    for name in names:
        group = [f for f in field_list if f["name"] == name]
        if group[0]["index"] is not None and (
            not isinstance(data[name], list) or len(data[name]) != len(group)
        ):
            raise ValueError(f"array value length mismatch for {name}")
    out: list[float] = []
    for f in field_list:
        val = data[f["name"]]
        if f["index"] is not None:
            val = val[f["index"]]
        out.append(number(val, f["type"]))
    return out


def validate_task(task: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Validate task schema, interface declarations, and all trace steps."""
    assert isinstance(task["id"], str) and task["id"]
    assert isinstance(task["instruction"], str) and task["instruction"]
    assert type(task["scan_ms"]) is int and 0 < task["scan_ms"] <= 10000
    fs = fields(task["interface"])
    assert task["tests"]
    names: set[str] = set()
    for test in task["tests"]:
        assert test["name"] not in names and test["steps"]
        names.add(test["name"])
        for step in test["steps"]:
            flat_values(step["inputs"], fs["inputs"])
            flat_values(step["expected"], fs["outputs"])
    assert 0 <= task.get("float_tolerance", 1e-5) <= 0.01
    return fs


def limited(
    command: list[str | Path],
    cwd: Path,
    seconds: int = 10,
    input_text: str | None = None,
) -> dict[str, Any]:
    """Run a compiler or compiled test binary under strict prlimit resource caps."""
    wrapped = [
        "prlimit",
        f"--cpu={seconds}",
        "--as=1073741824",
        "--fsize=16777216",
        "--nofile=64",
        "--",
        *map(str, command),
    ]
    try:
        proc = subprocess.run(
            wrapped,
            cwd=cwd,
            input=input_text,
            text=True,
            capture_output=True,
            timeout=seconds + 3,
        )
        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr[-12000:],
        }
    except subprocess.TimeoutExpired:
        return {"returncode": -999, "stdout": "", "stderr": "wall-clock timeout"}


def compile_st(code: str, directory: Path, matiec_dir: Path) -> dict[str, Any]:
    """Translate plain Structured Text to C via MatIEC iec2c."""
    clean_code = extract_st(code)
    reason = source_guard(clean_code)
    if reason:
        return {"status": "rejected_source", "diagnostic": reason}
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    normalized = strip_line_comments(clean_code)
    (directory / "program.st").write_text(normalized, encoding="utf-8")
    res = limited(
        [matiec_dir / "iec2c", "-I", matiec_dir / "lib", "-T", directory, directory / "program.st"],
        directory,
        seconds=10,
    )
    if res["returncode"]:
        return {
            "status": "st_compile_error",
            "diagnostic": res["stderr"],
            "returncode": res["returncode"],
        }
    return {
        "status": "st_compiled",
        "diagnostic": res["stderr"],
        "line_comments_removed": normalized != clean_code,
    }


def build_harness(interface: dict[str, Any], entry_name: str = "DUT") -> str:
    """Generate the C scan-cycle harness binding to entry_name."""
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", entry_name):
        raise ValueError(f"Invalid FUNCTION_BLOCK entry symbol: {entry_name!r}")
    fs = fields(interface)
    scan_lines: list[str] = []
    assign_lines: list[str] = []
    output_lines: list[str] = []
    for i, item in enumerate(fs["inputs"]):
        scan_lines.append(f'if (scanf("%lf", &v[{i}]) != 1) return 3;')
        val_expr = (
            f"({item['type']})v[{i}]"
            if item["type"] != "TIME"
            else f"__time_to_timespec(1, v[{i}], 0, 0, 0, 0)"
        )
        assign_lines.append(
            f"__SET_VAR(dut.,{item['name'].upper()},{item['suffix']},{val_expr});"
        )
    for i, item in enumerate(fs["outputs"]):
        expr = f"__GET_VAR(dut.{item['name'].upper()},{item['suffix']})"
        if item["type"] == "TIME":
            expr = f"(({expr}).tv_sec*1000.0 + ({expr}).tv_nsec/1000000.0)"
        sep = " " if i < len(fs["outputs"]) - 1 else "\n"
        output_lines.append(f'printf("%.17g%s", (double)({expr}), {json.dumps(sep)});')

    return (
        "#include <stdio.h>\n"
        "#include <string.h>\n"
        '#include "iec_std_lib.h"\n'
        '#include "accessor.h"\n'
        "/* Pinned MatIEC emits extra-prefixed symbols for ST TIME arithmetic. */\n"
        "#define _____time_add __time_add\n"
        "#define _____time_sub __time_sub\n"
        "TIME __CURRENT_TIME;\n"
        '#include "POUS.h"\n'
        '#include "POUS.c"\n'
        "int main(void) {\n"
        f"    {entry_name}_data__ dut;\n"
        "    memset(&dut, 0, sizeof(dut));\n"
        f"    {entry_name}_init__(&dut, 0);\n"
        "    int reset;\n"
        "    long ms;\n"
        f"    double v[{max(1, len(fs['inputs']))}];\n"
        '    while (scanf("%d %ld", &reset, &ms) == 2) {\n'
        "        " + "\n        ".join(scan_lines) + "\n"
        f"        if (reset) {{ memset(&dut, 0, sizeof(dut)); {entry_name}_init__(&dut, 0); }}\n"
        "        __CURRENT_TIME.tv_sec = ms / 1000;\n"
        "        __CURRENT_TIME.tv_nsec = (ms % 1000) * 1000000;\n"
        "        " + "\n        ".join(assign_lines) + "\n"
        f"        {entry_name}_body__(&dut);\n"
        "        " + "\n        ".join(output_lines) + "\n"
        "    }\n"
        "    return 0;\n"
        "}\n"
    )


def evaluate_task(
    task: dict[str, Any],
    code: str,
    mode: str = "strict",
    matiec_dir: str | Path | None = None,
    build_root: str | Path | None = None,
) -> dict[str, Any]:
    """Compile and execute one ST submission against a single task's scan scenarios."""
    if mode not in ("strict", "entry_bound"):
        raise ValueError(f"Unsupported evaluation mode: {mode!r}")

    fs = validate_task(task)
    matiec = resolve_matiec_dir(matiec_dir)
    clean_code = extract_st(code)
    code_sha256 = hashlib.sha256(code.encode("utf-8")).hexdigest()

    entry_name = "DUT"
    entry_binding: dict[str, Any] = {"adapted": False, "names": [], "bound_entry": "DUT"}
    if mode == "entry_bound":
        names = block_names(clean_code)
        entry_binding = {"adapted": False, "names": names, "bound_entry": "DUT"}

    base: dict[str, Any] = {
        "id": task["id"],
        "code_sha256": code_sha256,
        "compiled": False,
        "passed": False,
        "execution_score": 0.0,
        "scenarios": [],
    }
    if mode == "entry_bound":
        base["entry_binding"] = entry_binding

    guard_reason = source_guard(clean_code)
    if guard_reason:
        return {**base, "error": guard_reason}
    if not signature_matches(clean_code, task["interface"]):
        return {**base, "error": "public interface mismatch"}

    if mode == "entry_bound":
        names = entry_binding["names"]
        if len(names) == 1:
            entry_name = names[0].upper()
            entry_binding["adapted"] = entry_name != "DUT"
            entry_binding["bound_entry"] = entry_name

    if build_root is not None:
        Path(build_root).mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="plc-eval-", dir=build_root))
    try:
        translated = compile_st(clean_code, tmp_dir, matiec)
        base["compile"] = translated
        if translated["status"] != "st_compiled":
            return base

        (tmp_dir / "runner.c").write_text(
            build_harness(task["interface"], entry_name=entry_name),
            encoding="utf-8",
        )
        gcc_res = limited(
            [
                "gcc",
                "-std=c99",
                "-O1",
                "-fsanitize=undefined,bounds",
                "-fno-sanitize-recover=all",
                "-I",
                matiec / "lib" / "C",
                "runner.c",
                "-lm",
                "-o",
                "runner",
            ],
            tmp_dir,
            seconds=20,
        )
        if gcc_res["returncode"]:
            base["compile"] = {"status": "native_compile_error", "diagnostic": gcc_res["stderr"]}
            return base

        base["compiled"] = True
        is_extended = task.get("runtime") == "iec_scalar_array_v1"
        run_seconds = 3 if is_extended else 2
        scenarios: list[dict[str, Any]] = []

        for scenario in task["tests"]:
            input_lines: list[str] = []
            expected_rows: list[list[float]] = []
            for idx, step in enumerate(scenario["steps"]):
                in_vals = flat_values(step["inputs"], fs["inputs"])
                expected_rows.append(flat_values(step["expected"], fs["outputs"]))
                input_lines.append(
                    " ".join([str(int(idx == 0)), str(idx * task["scan_ms"]), *[str(v) for v in in_vals]])
                )
            run_res = limited(
                [tmp_dir / "runner"],
                tmp_dir,
                seconds=run_seconds,
                input_text="\n".join(input_lines) + "\n",
            )
            detail: dict[str, Any] = {
                "name": scenario["name"],
                "scans": len(input_lines),
                "passed": False,
            }
            if run_res["returncode"]:
                detail.update(
                    error="runtime_error_or_timeout",
                    diagnostic=run_res["stderr"],
                )
            else:
                out_lines = run_res["stdout"].splitlines()
                if len(out_lines) != len(input_lines):
                    detail["error"] = "unexpected output scan count"
                else:
                    failures: list[dict[str, Any]] = []
                    for scan_idx, (line, exp_vals) in enumerate(zip(out_lines, expected_rows)):
                        try:
                            actual_vals = [float(tok) for tok in line.split()]
                        except ValueError:
                            actual_vals = []
                        if len(actual_vals) != len(exp_vals):
                            failures.append({"scan": scan_idx, "error": "invalid output shape"})
                            continue
                        for field, got, exp in zip(fs["outputs"], actual_vals, exp_vals):
                            if field["type"] in ("REAL", "LREAL"):
                                if is_extended:
                                    tol = 1e-4 + abs(exp) * 2e-5
                                else:
                                    tol = task.get("float_tolerance", 1e-5)
                            else:
                                tol = 0.0
                            if not math.isfinite(got) or abs(got - exp) > tol:
                                if len(failures) < 8:
                                    failures.append(
                                        {
                                            "scan": scan_idx,
                                            "field": field["name"],
                                            "array_index": field["index"],
                                            "expected": exp,
                                            "actual": got,
                                        }
                                    )
                    detail["passed"] = not failures
                    if failures:
                        detail["failures"] = failures
            scenarios.append(detail)

        base["scenarios"] = scenarios
        n_scenarios = len(task["tests"])
        passed_scenarios = sum(1 for s in scenarios if s["passed"])
        base["passed"] = bool(n_scenarios) and passed_scenarios == n_scenarios
        base["execution_score"] = (100.0 * passed_scenarios / n_scenarios) if n_scenarios else 0.0
        return base
    finally:
        shutil.rmtree(tmp_dir)

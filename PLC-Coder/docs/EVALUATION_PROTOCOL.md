# Evaluation Protocol

## Toolchain & Resource Caps

- **Compiler**: Pinned `beremiz/matiec` commit `3a41303bcb4e50403417bc39c63f88981d7d961e` (`eval/bootstrap_matiec.sh`).
- **Native C Compiler**: `gcc -std=c99 -O1 -fsanitize=undefined,bounds -fno-sanitize-recover=all`.
- **Execution Caps (`prlimit`)**: CPU time capped per step (`10s` iec2c, `20s` gcc, `2s` scalar runner / `3s` extended `iec_scalar_array_v1` runner), virtual memory `1 GiB` (`--as=1073741824`), file size `16 MiB` (`--fsize=16777216`), max open files `64`.
- **Source Guard**: Rejects empty/oversized (`>100 KB`) submissions, `{`/`}` native-C pragmas, NUL bytes, and `#include`/`#define` directives.
- **Signature Guard**: Enforces exact `VAR_INPUT` and `VAR_OUTPUT` variable names, IEC types, and array bounds regardless of scoring mode.

## Scoring Modes (`--mode strict | entry_bound | both`)

1. **`strict`**: Requires `FUNCTION_BLOCK DUT` to match the generated C harness (`DUT_data__`, `DUT_init__`, `DUT_body__`).
2. **`entry_bound`**: Leaves source code, variable declarations, logic, and assertions untouched; when a submission defines exactly one `FUNCTION_BLOCK`, binds only the C harness symbols to that block name (`{NAME}_data__`, `{NAME}_init__`, `{NAME}_body__`).
3. **Per-task & aggregate metrics**:
   - Missing predictions remain in the denominator with score `0.0`.
   - Interface mismatches, compile errors, or non-terminating runs score `0.0`.
   - Task score is `100.0 * passed_scenarios / total_scenarios`.
   - `family_macro_score` (on the 150-task challenge) averages the 15 per-family mean scores.
   - Float tolerances: `1e-4 + abs(expected) * 2e-5` for `REAL`/`LREAL` under `iec_scalar_array_v1`; `task.get("float_tolerance", 1e-5)` for `version="1.0"` `REAL`/`LREAL`; `0` for all Boolean, integer, bitstring, and `TIME` outputs.

## Mutant & Protocol Verification

Run `python -m eval.verify_mutants --workers 8` after downloading `data/` and building MatIEC to independently verify:
- 150/150 challenge references compile and pass 100% of scenarios under `strict` mode.
- 520/520 logic mutants compile cleanly under MatIEC + UBSan/bounds-checked GCC and fail behavioral assertions.
- 15/15 family protocol controls (renaming `FUNCTION_BLOCK DUT` to `FUNCTION_BLOCK ControllerUnit`) fail `strict`, pass `entry_bound`, and still reject renamed mutants.

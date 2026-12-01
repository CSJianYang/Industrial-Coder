# Reproducibility Notes

This file is the public reproduction guide for the GitHub release.

## Environment

- Python: `3.12.12`
- Icarus Verilog: `12.0`
- Yosys: `0.33`
- Verilator: `5.020`
- OS: `Ubuntu 24.04.2 LTS`

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Public reproduction paths

### 1. Minimal smoke test

With the companion release archive (`VeriScope-bundles-v1.0.tar.gz`, available from [Hugging Face](https://huggingface.co/datasets/Multilingual-Multimodal-NLP/VeriScope) or [Harvard Dataverse](https://doi.org/10.7910/DVN/IZOTLO)) extracted as `bundles/`:

```bash
python3 scripts/run_public_eval.py \
  --problems bundles \
  --predictions examples/sample_predictions.json \
  --mode layout \
  --output outputs/layout_check.json
```

When cloning from GitHub directly, the included `data/public_subset/` can be
used for a two-problem smoke test without downloading the full dataset.

### 2. Objective execution only

Download the companion Dataverse archive, extract it so the bundle root is
available as `bundles/`, then run:

```bash
python3 scripts/run_public_eval.py \
  --problems bundles \
  --predictions examples/sample_predictions.json \
  --mode functional \
  --output outputs/functional_eval.json
```

Functional mode requires local `iverilog` and `vvp`. It compiles each prediction
against the public `testbench.v` shipped with the dataset.

### 3. Quality-aware aggregate checks

```bash
python3 - <<'PY'
import csv
from pathlib import Path

rows = list(csv.DictReader(Path("results/main_results.csv").open()))
print(f"models: {len(rows)}")
print("top combined:", rows[0]["Model"], rows[0]["Avg Combined Score"])
PY
```

The public release provides the judge prompt templates and aggregate result
tables used in the paper. Re-running closed-model generations and proprietary
judge calls requires external provider access.

## Closed-model dependencies

Some leaderboard results in the paper depend on third-party model APIs that are not redistributed here.

- Fully reproducible from the public release:
  - benchmark bundle loading
  - compilation and simulation
  - public layout validation without access to `reference.v`
  - score aggregation over provided predictions
  - table and figure checks against released aggregate CSV files

- Not fully reproducible without external API access:
  - proprietary model generations
  - proprietary judge calls
  - regeneration of closed-model raw outputs

## Pinned review snapshot

- release version: `v1.0`
- dataset tier mapping: `evaluated_tiers.csv`
- prompt templates: files under `prompts/`
- judge configuration: deterministic temperature-0 runs described in the paper
- aggregate result tables: files under `results/`

# VeriScope evaluation

This directory contains the public evaluation suite for **VeriScope** (*VeriScope: Measuring Verification-Ready Verilog Artifacts*, NeurIPS 2026 Evaluations and Datasets Track).

- **Paper:** [OpenReview](https://openreview.net/forum?id=sH1tih031m) · [NeurIPS 2026 Poster](https://neurips.cc/virtual/2026/poster/138988)
- **Dataset (Hugging Face):** [Multilingual-Multimodal-NLP/VeriScope](https://huggingface.co/datasets/Multilingual-Multimodal-NLP/VeriScope)
- **Dataset (Harvard Dataverse):** [doi:10.7910/DVN/IZOTLO](https://doi.org/10.7910/DVN/IZOTLO)
- **Upstream repository:** [zwpride/VeriScope](https://github.com/zwpride/VeriScope)

## What this directory contains

- benchmark-side evaluation code (`scripts/run_public_eval.py`)
- benchmark bundle validators and two-problem offline smoke subset (`data/public_subset/`)
- execution harness integration (Icarus Verilog `iverilog` / `vvp`)
- generation and judge prompt rubrics (`prompts/README.md`)
- aggregate result tables for the reported paper comparisons (`results/`)
- dataset layout, third-party assets, and reproducibility documentation (`docs/`, `REPRODUCIBILITY.md`)

```text
evaluation/VeriScope/
├── README.md
├── LICENSE
├── requirements.txt
├── REPRODUCIBILITY.md
├── docs/
│   ├── DATASET_LAYOUT.md
│   ├── THIRD_PARTY_ASSETS.md
│   └── SAFETY_AND_LIMITATIONS.md
├── data/public_subset/
├── scripts/
├── prompts/
├── examples/
└── results/
```

## Scope

VeriScope evaluates first-pass Verilog generation on **568 benchmark problems** in a deployment-style workflow. Each task is packaged as a reusable problem bundle (`problem.md`, `config.yaml`, `testbench.v`), and each model submission is assessed with:

- objective execution (compilation and testbench simulation)
- RTL-level review
- artifact-level review (waveform and circuit evidence)

The public dataset excludes `reference.v` by default; public evaluation only requires the task brief, interface metadata, and testbench. For paper results, group by `evaluated_tiers.csv` (`L1=233`, `L2=134`, `L3=106`, `L4=92`, `L5=3`), with analysis over both the full benchmark and the stricter `L3--L4+` slice.

## Setup

From the `Industrial-Coder` repository root, enter the benchmark directory and install its Python dependencies:

```bash
cd evaluation/VeriScope
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

To run functional simulation (`--mode functional`), also install Icarus Verilog (`iverilog` and `vvp`).

## Dataset download

Browse the 568 tasks in `data/test.jsonl` on Hugging Face:
- [Browse the test split](https://huggingface.co/datasets/Multilingual-Multimodal-NLP/VeriScope/blob/main/data/test.jsonl) (`SHA-256: e61a59340eb57c2cfef73d75788bdafa309412c27a5592a92e1f7ad263472bcf`)

Or load it directly with `datasets`:

```python
from datasets import load_dataset

tasks = load_dataset("Multilingual-Multimodal-NLP/VeriScope", split="test")
print(tasks[0]["problem"])
```

For the directory-based bundle evaluator (`scripts/run_public_eval.py`), download `VeriScope-bundles-v1.0.tar.gz` (`SHA-256: 923fe2380e1fef5313060b7241ca8f0855e7cad0df4edf5f5aff677d6ff208fa`) from either:
- [Hugging Face (`upstream/VeriScope-bundles-v1.0.tar.gz`)](https://huggingface.co/datasets/Multilingual-Multimodal-NLP/VeriScope/resolve/main/upstream/VeriScope-bundles-v1.0.tar.gz)
- [Harvard Dataverse (`doi:10.7910/DVN/IZOTLO`)](https://doi.org/10.7910/DVN/IZOTLO)

Extract it into `bundles/`:

```bash
tar -xzf VeriScope-bundles-v1.0.tar.gz
```

## Quick start

### Offline smoke test (no download required)

Validate the included two-problem subset under `data/public_subset/`:

```bash
python3 scripts/run_public_eval.py \
  --problems data/public_subset \
  --predictions examples/sample_predictions.json \
  --mode layout \
  --output outputs/smoke_layout.json
```

With Icarus Verilog installed, run functional execution on the smoke subset:

```bash
python3 scripts/run_public_eval.py \
  --problems data/public_subset \
  --predictions examples/sample_predictions.json \
  --mode functional \
  --output outputs/smoke_functional.json
```

### Full 568-problem evaluation

After extracting `VeriScope-bundles-v1.0.tar.gz` into `bundles/`, run layout validation or functional simulation against your predictions JSON file:

```bash
python3 scripts/run_public_eval.py \
  --problems bundles \
  --predictions /path/to/predictions.json \
  --mode functional \
  --output outputs/functional_eval.json
```

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for environment versions, judge prompt rubrics, aggregate CSV checks, and reproducibility scope.

## License split

Evaluation code is released under **Apache-2.0** (see [LICENSE](LICENSE)). Dataset bundles on Hugging Face and Harvard Dataverse are released under **CC BY 4.0**; third-party source material used during construction is not redistributed verbatim (see [docs/THIRD_PARTY_ASSETS.md](docs/THIRD_PARTY_ASSETS.md)).

## Citation

If you use VeriScope in your research, please cite:

```bibtex
@inproceedings{zhang2026veriscope,
  title={{VeriScope}: Measuring Verification-Ready {Verilog} Artifacts},
  author={Wei Zhang and Jian Yang and Jiajun Wu and Junhang Cheng and Chufan He and Yihang Lou and Xianglong Liu},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS), Evaluations and Datasets Track},
  year={2026},
  url={https://openreview.net/forum?id=sH1tih031m}
}
```

# PLC-Coder (PLC-Bench)

This directory contains the public code, standalone `MatIEC -> C -> GCC` execution evaluator, documentation, and benchmark results for **PLC-Coder / PLC-Bench** (IEC 61131-3 Structured Text generation and stateful verification).

## Official Links

| Resource | Location |
| --- | --- |
| **Upstream GitHub Repository (Primary)** | [https://github.com/zwpride/PLC-Bench](https://github.com/zwpride/PLC-Bench) |
| **Industrial-Coder Directory** | [CSJianYang/Industrial-Coder/PLC-Coder](https://github.com/CSJianYang/Industrial-Coder/tree/main/PLC-Coder) |
| **HuggingFace Collection (All Releases)** | [PLC-Bench Collection](https://huggingface.co/collections/Multilingual-Multimodal-NLP/plc-bench-6b1e82e9279c29b5f1b10a88) |
| **HuggingFace Dataset** | [`Multilingual-Multimodal-NLP/PLC-Bench`](https://huggingface.co/datasets/Multilingual-Multimodal-NLP/PLC-Bench) |
| **SFT Baseline (7.6B BF16)** | [`Multilingual-Multimodal-NLP/PLC-SFT`](https://huggingface.co/Multilingual-Multimodal-NLP/PLC-SFT) |
| **SFT + RL (7.6B BF16)** | [`Multilingual-Multimodal-NLP/PLC-RL`](https://huggingface.co/Multilingual-Multimodal-NLP/PLC-RL) |
| **SFT + OPD (7.6B BF16)** | [`Multilingual-Multimodal-NLP/PLC-OPD`](https://huggingface.co/Multilingual-Multimodal-NLP/PLC-OPD) |
| **SFT + RL + OPD (7.6B BF16)** | [`Multilingual-Multimodal-NLP/PLC-RL-OPD`](https://huggingface.co/Multilingual-Multimodal-NLP/PLC-RL-OPD) |

## Overview

PLC-Bench pairs an IEC 61131-3 Structured Text training/evaluation dataset with a deterministic execution harness (`MatIEC -> C -> GCC` with `ubsan`/`bounds` sanitization and `prlimit` sandboxing):

- **10,000** SFT examples across 2,034 ST program units (`desc_to_code`, `code_to_desc`, `scan_trace_prediction`, `code_repair`, `code_completion`).
- **1,000** Compositional Evaluation tasks (`13` single-primitive tasks + `987` held-out two-primitive combinations; `7,346` scenarios, `463,147` scans).
- **150** Stateful Dependency & Recovery Challenge tasks across `15` authored state-machine task families (`10` variants per family; `1,100` scenarios, `280,540` scans, `390` hand-reasoned trajectory anchors, and `520` compile-valid logic mutants).

## Recorded Model Results

One sampled completion per task (`seed=42`, `temperature=0.7`, `top_p=0.8`, `top_k=20`, `repetition_penalty=1.05`, 128K YaRN context override, 8,192 output limit, zero LLM judge or repair). Strict `DUT` and sole-block `entry_bound` scoring produce identical scores for all four checkpoints:

| Model | HuggingFace | Comp. Score (/100) | Comp. Compiles | Comp. All Pass | Challenge Score (/100) | Challenge Compiles | Challenge All Pass |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `PLC-SFT` | [`Multilingual-Multimodal-NLP/PLC-SFT`](https://huggingface.co/Multilingual-Multimodal-NLP/PLC-SFT) | 66.80 | 756/1000 | 630/1000 | 2.66 | 43/150 | 0/150 |
| `PLC-RL` | [`Multilingual-Multimodal-NLP/PLC-RL`](https://huggingface.co/Multilingual-Multimodal-NLP/PLC-RL) | 90.99 | 953/1000 | 890/1000 | 2.83 | 48/150 | 0/150 |
| `PLC-OPD` | [`Multilingual-Multimodal-NLP/PLC-OPD`](https://huggingface.co/Multilingual-Multimodal-NLP/PLC-OPD) | 84.14 | 908/1000 | 809/1000 | 1.35 | 54/150 | 0/150 |
| `PLC-RL-OPD` | [`Multilingual-Multimodal-NLP/PLC-RL-OPD`](https://huggingface.co/Multilingual-Multimodal-NLP/PLC-RL-OPD) | 86.24 | 918/1000 | 843/1000 | 3.58 | 50/150 | 1/150 |

See [results/challenge_family_scores.csv](results/challenge_family_scores.csv) for per-family breakdowns across all 15 challenge families.

## Quickstart

### 1. Enter Directory (or Clone Upstream) & Install Python Dependencies

From the `Industrial-Coder` repository root:

```bash
cd PLC-Coder
pip install -r requirements.txt
```

Or clone the standalone upstream repository directly:

```bash
git clone https://github.com/zwpride/PLC-Bench.git
cd PLC-Bench
pip install -r requirements.txt
```

### 2. Build Pinned MatIEC (`3a41303bcb4e50403417bc39c63f88981d7d961e`)

Requires standard Linux build tools (`git`, `autoconf`, `automake`, `libtool`, `bison`, `flex`, `gcc`, `make`) and `prlimit`:

```bash
bash eval/bootstrap_matiec.sh
```

Or point `MATIEC_DIR` / `--matiec-dir` to an existing MatIEC build.

### 3. Download Benchmark Data from HuggingFace

```bash
python scripts/download_data.py
```

### 4. Verify Reference Solutions & 520 Logic Mutants

```bash
python -m eval.verify_mutants --workers 8
```

### 5. Evaluate Predictions (`strict` vs `entry_bound`)

Predictions must be JSONL lines with `{"id": "<task_id>", "code": "<ST source or single fenced block>"}` (see [examples/sample_predictions.jsonl](examples/sample_predictions.jsonl)):

```bash
python -m eval.evaluate \
  --eval data/challenge_eval.jsonl \
  --predictions your_predictions.jsonl \
  --mode both \
  --workers 8 \
  --report reports/challenge_eval_report.json
```

See [docs/DATASET_LAYOUT.md](docs/DATASET_LAYOUT.md) and [docs/EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md) for schemas, float tolerances, and scoring semantics.

## Limitations

- Both the compositional benchmark and the 150-task challenge consist of synthetic or reconstructed scan-cycle `FUNCTION_BLOCK` problems evaluated at a fixed 10 ms scan period; the 15 challenge families (10 variants each) do not represent 150 independent industrial projects.
- Finite scan-trace execution does not verify untested state histories, real-time jitter, or vendor-specific PLC hardware runtimes.
- No PLC-engineer acceptance or physical closed-loop plant validation is claimed; validate generated ST programs independently before industrial deployment.

## License

Released under the [Apache License 2.0](LICENSE).

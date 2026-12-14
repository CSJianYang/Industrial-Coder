# PLC-Bench Dataset Layout

All large JSONL files live on HuggingFace at [`Multilingual-Multimodal-NLP/PLC-Bench`](https://huggingface.co/datasets/Multilingual-Multimodal-NLP/PLC-Bench) and can be downloaded with `python scripts/download_data.py`.

## Data Files

| File | Rows | Details |
| --- | ---: | --- |
| `data/sft_train.jsonl` | 10,000 | 2,034 IEC 61131-3 ST program units across 5 task forms: `desc_to_code` (2,034), `code_to_desc` (2,034), `scan_trace_prediction` (2,158), `code_repair` (1,887), `code_completion` (1,887). Split: 9,003 optimization / 997 validation. 94.35% (9,435 rows) derived from 1,887 controlled synthetic programs; 565 rows from 147 reconstructed/relabeled units. |
| `data/compositional_eval.jsonl` | 1,000 | 13 core single-primitive tasks (`version="1.0"`) + 987 held-out two-primitive combinations (`version="5.0"`), totaling 7,346 scenarios and 463,147 scan steps at 10 ms scan period. |
| `data/compositional_prompts.jsonl` | 1,000 | Model-facing chat prompts matching `compositional_eval.jsonl` IDs, including the shared MatIEC compiler contract and clarified `TON` Active wording. |
| `data/challenge_eval.jsonl` | 150 | 15 authored state-machine task families x 10 variants, totaling 1,100 scenarios and 280,540 scan steps (`>=6` scenarios and at least one trace `>=256` scans per task). |
| `data/challenge_prompts.jsonl` | 150 | Model-facing chat prompts (requirements and interfaces only; references and expected traces excluded). |
| `data/challenge_references.jsonl` | 150 | Gold IEC 61131-3 ST reference implementations (`FUNCTION_BLOCK DUT`), all verified passing via MatIEC/GCC. |
| `data/challenge_mutants.jsonl` | 520 | Compile-valid targeted logic mutants (`>=3` per challenge task); every mutant compiles cleanly and fails behavioral assertions. |
| `data/challenge_hand_anchors.jsonl` | 150 | 390 hand-reasoned scan-trajectory anchor checks matching the transition oracles. |

# Seed evaluation

The [HF evaluation supplement](https://huggingface.co/datasets/Multilingual-Multimodal-NLP/Kernel-RSI/tree/main/evaluation)
contains reference implementations, dev and heldout input constructors, correctness tests,
benchmarks and the original evaluator for all 3,878 published seed instances.
The evaluator source is also mirrored under `evaluation/` in this repository.

## Download and run

Use Python 3.12 on Linux with a CUDA GPU for evaluation:

```bash
python -m pip install huggingface_hub
python scripts/download_evaluation.py --output evaluation-data
python evaluation-data/run_seed.py --list
python evaluation-data/run_seed.py \
  --instance A__aten__syn_1d57ba4a0d40502a6471 --describe

CUDA_VISIBLE_DEVICES=0 timeout 1200s python evaluation-data/run_seed.py \
  --instance A__aten__syn_1d57ba4a0d40502a6471 \
  --candidate candidate.py --purpose final --output results/example.json
```

The downloader pins one HF commit, verifies the archive SHA-256 and every extracted
file, rejects unsafe paths, and refuses to overwrite an existing output directory.
It downloads only the evaluation bundle, not the 9 GB rollout table.

`INSTANCE_MAP.json` / `INSTANCE_MAP.tsv` map each published `instance_id` to exact
`baseline.py`, `test_correctness.py`, `inputs.py`, `heldout.json` and `benchmark.py`
paths. The versioned internal task identifier is retained separately as
`source_instance_id`; join rollouts using `instance_id`.

## Environment and results

The recorded environment is Python 3.12.12, torch 2.9.0+cu128, Triton 3.5.0,
vLLM 0.13.0+cu128 and pytest 8.4.2, on H20/H200. See `ENVIRONMENT.json` in the
bundle. Install pydantic 2, numpy, scipy and PyYAML as well. vLLM and cuBLAS tasks
need the corresponding CUDA libraries/native extensions. Use an isolated GPU and
run tasks serially on each GPU for comparable timing.

`--purpose final` runs dev plus heldout checks and retains the original static,
dual-execution and GPU-profiling anti-hack checks. Passing final candidates are
benchmarked using the task's own benchmark. `iteration` checks dev only.
`--control positive` checks the reference implementation; it is a diagnostic and
must not be reported as a model score. A correctness pass with
`performance_status=failed` and `speedup=null` is not a measured speedup.

Model candidates need to export every interface listed by `--describe`.
The local runner needs neither company infrastructure nor an MCP credential.
For new agent rollouts, [the collection integration](rollout.md) still requires
a separately deployed session/MCP service. The archive does not deploy that service.

## Scope and validation

These are the seed tasks' own dev/heldout inputs. They are not the separate
official 207-task evaluation used in the Alpha model's historical score and do
not establish an independent generalization split.

All 3,878 IDs and instruction hashes were checked against the published HF data.
Evaluator, baseline, input-construction and test Python files are byte-identical
to their original evaluation snapshots. Internal provenance paths in JSON metadata
were redacted, and affected catalog/file hashes were recomputed; original hashes
are recorded in `PUBLICATION_CHANGES.json`. `VALIDATION.json` and `CPU_SMOKE.json`
describe automated checks. The release did not rerun all GPU evaluations or verify
identical timing on other GPU models.

Project code is Apache-2.0; original task instructions/data use CC BY 4.0.
Third-party components retain their licenses and notices bundled with the evaluator.

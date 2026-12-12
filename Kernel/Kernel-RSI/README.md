# Kernel-RSI

Public tools for GPU kernel agent rollout collection, trajectory-to-SFT conversion,
and Qwen3.6-35B-A3B training.

| Resource | Contents |
| --- | --- |
| [Dataset](https://huggingface.co/datasets/Multilingual-Multimodal-NLP/Kernel-RSI) | 20,216 seed rollouts and 3,878 task instances, CC BY 4.0 |
| [Seed evaluation](docs/evaluation.md) | Baselines, dev/heldout inputs, correctness tests and evaluator for all 3,878 instances |
| [Alpha model](https://huggingface.co/Multilingual-Multimodal-NLP/Kernel-RSI-35B-A3B-Alpha) | Step-500 checkpoint trained on official-test-set teacher trajectories |
| [Collection](https://huggingface.co/collections/Multilingual-Multimodal-NLP/kernel-rsi-6b18ed1b329e0d1964614547) | Dataset and model |

The seed dataset records 18,916 correct and 1,300 incorrect rollouts. Every
rollout has an `instance_id` linking it to the instruction and environment in
`instance/instances.jsonl`. Of the 3,878 instances, 2,421 have released rollouts.
These are source evaluation labels, not independent correctness guarantees.

**The alpha model uses a separate official-test-set training corpus, not this
seed dataset.** Its combined original-run and repair-retest result of 147/207
(71.01%) is not held-out benchmark performance. See the model card for details.

## Read the dataset

Run commands from this `Kernel/Kernel-RSI` directory. Python 3.10+ is required.

```bash
python -m pip install datasets huggingface-hub
```

```python
from datasets import load_dataset

repo = "Multilingual-Multimodal-NLP/Kernel-RSI"
instances = {x["instance_id"]: x for x in
             load_dataset(repo, "instances", split="train", streaming=True)}
rollout = next(iter(load_dataset(repo, "rollouts", split="train", streaming=True)))
print(instances[rollout["instance_id"]]["instruction"])
for event in rollout["events"]:
    print(event["type"], event["content"])
```

The root `rollouts.jsonl` has one row per trajectory. Event content is text or
a JSON string; the accompanying metadata retains every original event field.
The dataset card documents the reversible schema. The `train` split is a
storage convention; this release does not define independent train/test splits.

## Download and convert to SFT

The download helper pins the resolved HF revision, verifies both JSONL hashes,
and reconstructs the native task and rollout directories. Allow about 20 GB
for the cached download and reconstructed corpus, plus space for SFT output.
The output directory must not already exist.

```bash
python scripts/download_dataset.py --output data

python scripts/convert_trajectories.py \
  --rollouts data/.trajectories/seed-trajectory \
  --tasks data/tasks/seed-tasks \
  --output seed-trajectory.sft.jsonl \
  --expected-sessions 20216 --expected-rows 23991
```

For an existing HF download, use `--source /path/to/dataset`. Use `--revision`
to pin a particular release. Reconstruction preserves JSON values and event
order, while recalculating hashes for the serialized native files.

Conversion retains successful and unsuccessful trajectories by default,
including thinking and tool interactions. `--outcome correct` selects correct
sessions; `--min-speedup 2.0` selects correct sessions with measured speedup
strictly greater than 2.0. `--limit 64` provides a small trial conversion.

## Collect new trajectories

Each task provides an instruction, task TOML and Harbor solver Dockerfile.
Reference implementations, dev/heldout inputs and the standalone GPU evaluator
are available in the [evaluation supplement](docs/evaluation.md). Live agent
collection additionally requires a compatible session/MCP service and session
configuration; the standalone supplement does not deploy that service.

```bash
python -m pip install 'harbor==0.28.0'
python scripts/collect_rollouts.py \
  --task data/tasks/seed-tasks/A__aten__syn_1d57ba4a0d40502a6471 \
  --session-file /path/to/session.json \
  --output /path/to/harbor-run \
  --model anthropic/claude-sonnet-4-6
```

See [collection and evaluator setup](docs/rollout.md).

## Train

The [training guide](docs/training.md) covers snapshot creation, CPU encoding
and distributed training. [The recipe](configs/qwen36-35b-a3b-sft.yaml) supplies
the Qwen3.6-35B-A3B settings. These scripts describe the public seed training
workflow; they do not claim to reproduce the separate alpha training corpus.

## License

Project code, documentation and environment configurations use
[Apache 2.0](LICENSE). Original released task instructions and trajectories use
[CC BY 4.0](LICENSE-DATA). Third-party materials retain their respective licenses.

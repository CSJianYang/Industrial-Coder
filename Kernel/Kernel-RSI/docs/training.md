# Train Qwen3.6-35B-A3B on seed trajectories

The [training recipe](../configs/qwen36-35b-a3b-sft.yaml) specifies the model,
optimizer, context length, and parallelism. The seed archive uses one event
JSONL file per session. Its index supplies the task ID, round, outcome, speedup,
and rollout SHA-256. Conversion reconstructs assistant text, thinking and tool
interactions, with a new row at each recorded compaction boundary. It derives
tool schemas from observed tool names and reads the opening instruction from
the matching task directory.

## Build a training snapshot

First run `python scripts/download_dataset.py --output data` from the project
directory to obtain and reconstruct the public seed corpus. This guide trains
on that seed corpus; the separately published alpha checkpoint used
official-test-set teacher trajectories and is not reproduced by these data.

Use Python 3.10 or later for conversion and CPU preparation. The encoder
uses the tokenizer and chat template from the pinned public
[Qwen model revision](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/995ad96eacd98c81ed38be0c5b274b04031597b0).
Download the full model for training. CPU conversion only needs `tokenizer.json`
and `chat_template.jinja` from the same revision.

```bash
python -m pip install PyYAML Jinja2 tokenizers huggingface-hub

export QWEN_MODEL=/path/to/Qwen3.6-35B-A3B
hf download Qwen/Qwen3.6-35B-A3B \
  --revision 995ad96eacd98c81ed38be0c5b274b04031597b0 \
  --local-dir "$QWEN_MODEL"

python scripts/convert_trajectories.py \
  --rollouts data/.trajectories/seed-trajectory --tasks data/tasks/seed-tasks \
  --snapshot ../seed-sft-snapshot --tokenizer "$QWEN_MODEL"
```

To try a small snapshot, add `--limit 64`. Use `--outcome correct` or
`--outcome incorrect` to select an outcome. A positive `--min-speedup` keeps
correct sessions with a measured speedup strictly above the threshold. The
default of zero applies no speedup filter. Output includes the SFT JSONL,
selected-session ledger, and manifest with dataset and tokenizer hashes.

The encoder preserves the task and tool results as context. Assistant text,
reasoning and tool calls retain their field-level loss masks when packed.

## Prepare and launch a run

Set up a CUDA Python 3.12+ environment following the
[Megatron-SWIFT installation guide](https://swift.readthedocs.io/en/v4.6/Megatron-SWIFT/Quick-start.html).
The reference software versions are PyTorch `2.10.0` with CUDA 12.9,
MS-Swift `4.6.1`, Megatron-Core `0.18.0`, MCore-Bridge `1.7.1`, and
Transformers `5.8.1`. Install Transformer Engine and FlashAttention for the
CUDA/PyTorch combination. The 262,144-token recipe requires enough accelerator
memory for the selected topology.

The checked-in default is four nodes with eight GPUs each. To prepare one node
with eight GPUs, set the pipeline size to one as below. For 32 GPUs, use the
recipe defaults. For 64 GPUs, set `--nodes 8 --gpus-per-node 8`.

```bash
export RSI_TRAIN_ENV=/path/to/training-venv
export RSI_RUN=/path/to/new/qwen-sft-run

python scripts/prepare_training.py \
  --export ../seed-sft-snapshot --run "$RSI_RUN" \
  --model "$QWEN_MODEL" --tokenizer "$QWEN_MODEL" --python-env "$RSI_TRAIN_ENV" \
  --nodes 1 --gpus-per-node 8 --pipeline-parallel-size 1

bash "$RSI_RUN/training/node.sh"
```

For multi-node training, run the same `node.sh` on every host. Use a shared
run directory and model path. Set `RANK` to the zero-based node rank and use
the same `MASTER_ADDR` and `MASTER_PORT` everywhere. The launcher uses
`torchrun` with the topology from the prepared run. Rank zero validates the
dataset and matching model tokenizer, builds the token cache, and checks it
against the Swift tokenizer and collator before starting training.

The CPU token cache can also be built before allocating GPUs by running
`python "$RSI_RUN/training/prepare_data.py"` with the preparation dependencies
installed and the model tokenizer visible.

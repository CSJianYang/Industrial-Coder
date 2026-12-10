#!/usr/bin/env bash
set -euo pipefail
RUN="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export KGB_TRAINING_ATTEMPT_ROOT="$RUN/.."
readarray -t TOPOLOGY < <(python3 - "$RUN/topology.json" <<'PYTHON'
import json
import sys

with open(sys.argv[1]) as stream:
    topology = json.load(stream)
for key in ('nodes', 'gpus_per_node', 'python_env'):
    print(topology[key])
PYTHON
)
NODES="${TOPOLOGY[0]}"
LOCAL_GPUS="${TOPOLOGY[1]}"
TRAIN_PYTHON="${TOPOLOGY[2]}/bin/python"
if [[ "$NODES" -eq 1 ]]; then
    RANK="${RANK:-0}"
    MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
    MASTER_PORT="${MASTER_PORT:-29500}"
else
    : "${RANK:?Set the node rank on each host}" "${MASTER_ADDR:?Set the rank-zero host address}" \
      "${MASTER_PORT:?Set the rendezvous port}"
fi
if [[ ! "$RANK" =~ ^(0|[1-9][0-9]*)$ || "$RANK" -ge "$NODES" ]]; then
    echo "Node rank must be between 0 and $((NODES - 1))" >&2
    exit 2
fi
export RANK MASTER_ADDR MASTER_PORT
export WORLD_SIZE="$NODES"
NODE="$RUN/runtime/$(hostname)"
mkdir -p "$NODE" "$RUN/logs"
exec > >(tee -a "$RUN/logs/$(hostname).log") 2>&1
TELEMETRY_PID=''
TMPDIR="$(mktemp -d /tmp/krs.XXXXXXXX)"
export TMPDIR
cleanup() {
    local result=$?
    if [[ -n "$TELEMETRY_PID" ]]; then
        kill "$TELEMETRY_PID" 2>/dev/null || true
        wait "$TELEMETRY_PID" 2>/dev/null || true
    fi
    printf '%s\n' "$result" > "$NODE/exit-code.txt"
    if [[ "$TMPDIR" == /tmp/krs.* ]]; then
        rm -rf -- "$TMPDIR"
    fi
}
trap cleanup EXIT
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HOME="$RUN/cache/hf" MODELSCOPE_CACHE="$RUN/cache/modelscope"
export XDG_CACHE_HOME="$NODE/cache" TORCH_HOME="$NODE/cache/torch"
export TRITON_CACHE_DIR="$NODE/cache/triton" CUDA_CACHE_PATH="$NODE/cache/cuda"
export TORCH_EXTENSIONS_DIR="$NODE/cache/torch-extensions" MPLCONFIGDIR="$NODE/cache/matplotlib"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export USE_MCORE_GDN=1
mkdir -p "$TMPDIR"
cd "$RUN"
"$TRAIN_PYTHON" - "$LOCAL_GPUS" <<'PYTHON'
import sys

import torch

visible = torch.cuda.device_count()
expected = int(sys.argv[1])
if visible < expected:
    raise SystemExit(f'Training needs {expected} visible CUDA devices on this node, found {visible}.')
PYTHON
"$TRAIN_PYTHON" -B "$RUN/telemetry.py" &
TELEMETRY_PID=$!
"$TRAIN_PYTHON" -B "$RUN/startup_preflight.py"
"$TRAIN_PYTHON" -B "$RUN/launch.py"

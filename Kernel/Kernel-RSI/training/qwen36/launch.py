"""Launch the requested training topology and fail explicitly after 30 minutes without an update."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from cli_config import trainer_argv, validate_trainer_argv

RUN = Path(__file__).resolve().parent


def main():
    topology=json.loads((RUN/'topology.json').read_text())
    nodes, local_gpus=topology['nodes'],topology['gpus_per_node']
    assert int(os.environ['WORLD_SIZE']) == nodes
    os.environ['KERNEL_RSI_GPUS']=str(nodes*local_gpus)
    cfg = json.loads((RUN / 'train-config.json').read_text())
    cmd = [sys.executable, '-m', 'torch.distributed.run', '--nnodes', str(nodes),
           '--nproc_per_node', str(local_gpus), '--node_rank', os.environ['RANK'],
           '--master_addr', os.environ['MASTER_ADDR'], '--master_port', os.environ['MASTER_PORT'],
           '--rdzv_conf', 'timeout=1800', str(RUN / 'entry.py')]
    validate_trainer_argv(cfg)
    cmd += trainer_argv(cfg)
    print('KGB_TRAIN_STAGE formal', flush=True)
    started = time.time()
    proc = subprocess.Popen(cmd, cwd=RUN, start_new_session=True)
    try:
        while True:
            try:
                result = proc.wait(timeout=30)
                if result:
                    raise subprocess.CalledProcessError(result, cmd)
                return
            except subprocess.TimeoutExpired:
                updates = RUN / 'hardware/updates-rank-0.jsonl'
                last = updates.stat().st_mtime if updates.exists() else started
                if time.time() - last > 1800:
                    raise TimeoutError('No optimizer update for 1800 seconds; inspect faulthandler stacks')
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


if __name__ == '__main__':
    main()

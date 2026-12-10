import json
import os
from pathlib import Path
import subprocess
import time

RUN = Path(__file__).resolve().parent
node = os.environ['RANK']
out = RUN / 'telemetry'
out.mkdir(exist_ok=True)
fields = ['index', 'memory.used', 'memory.total', 'utilization.gpu', 'power.draw']
with (out / f'node-{node}.jsonl').open('a', buffering=1) as log:
    while True:
        result = subprocess.run(['nvidia-smi', '--query-gpu=' + ','.join(fields),
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True)
        if result.returncode == 0:
            gpus = [dict(zip(fields, [float(x.strip()) for x in line.split(',')]))
                    for line in result.stdout.splitlines() if line.strip()]
            log.write(json.dumps(dict(time=time.time(), node=node, gpus=gpus)) + '\n')
        time.sleep(30)

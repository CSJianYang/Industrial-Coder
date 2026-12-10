from pathlib import Path
import json,os,subprocess,sys,time,hashlib
RUN=Path(__file__).resolve().parent
ROOT=RUN.parent
PREFLIGHT=ROOT/'STARTUP_PREFLIGHT.json'
def publish_preflight(result):
 pending=PREFLIGHT.with_suffix('.next')
 pending.write_text(json.dumps(result)+'\n')
 os.replace(pending,PREFLIGHT)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
if int(os.environ['RANK'])==0:
 try:
  if not all(sha(ROOT/n)==d for n,d in json.loads((ROOT/'CODE_FINGERPRINT.json').read_text()).items()):
   raise ValueError('Run code or configuration changed after preparation')
  manifest=json.loads((ROOT/'DATASET_MANIFEST.json').read_text())
  expected_ledger=manifest.get('selected_ledger_sha256')
  if expected_ledger and sha(ROOT/'snapshot-ledger.jsonl')!=expected_ledger:
   raise ValueError('Selected ledger changed after preparation')
  config=json.loads((RUN/'train-config.json').read_text())
  model=Path(config['model'])
  weights=sorted(model.glob('*.safetensors'))
  if not weights or not (model/'config.json').is_file():
   raise FileNotFoundError(f'Base model weights are not visible on the training mount: {model}')
  for name, expected in json.loads((RUN/'pinned-export-tokenizer.json').read_text()).items():
   if sha(model/name)!=expected:
    raise ValueError(f'Training tokenizer differs from the verified export: {name}')
  from cli_config import validate_trainer_argv
  validate_trainer_argv(config)
  subprocess.run([sys.executable,'-u',str(RUN/'prepare_data.py')],check=True)
  subprocess.run([sys.executable,'-u',str(ROOT/'runtime_preflight.py')],check=True,env=dict(os.environ,KGB_TRAINING_ROOT=str(ROOT)))
  r=json.loads((ROOT/'RUNTIME_PREFLIGHT.json').read_text())
  assert r['status']=='passed' and r['rows_checked']==manifest['actual_rows'] and r['source_sha256']==manifest['clean_sha256']
  assert all(sha(ROOT/n)==d for n,d in json.loads((ROOT/'CODE_FINGERPRINT.json').read_text()).items())
  publish_preflight(dict(status='passed',at=time.time(),rows=manifest['actual_rows']))
 except BaseException as e:
  publish_preflight(dict(status='failed',at=time.time(),error_type=type(e).__name__,error=str(e)[:800]))
  raise
deadline=time.monotonic()+14400
while True:
 if PREFLIGHT.exists():
  r=json.loads(PREFLIGHT.read_text());assert r['status']=='passed',r;break
 if time.monotonic()>deadline:raise TimeoutError('Master data preparation exceeded 4h')
 time.sleep(5)
print('MANDATORY_STARTUP_PREFLIGHT_PASSED',flush=True)

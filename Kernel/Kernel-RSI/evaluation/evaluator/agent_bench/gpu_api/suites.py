"""Fixed, administrator-installed supplemental workload catalog."""
import hashlib
import json
from pathlib import Path
from .protocol import ROOT

CATALOG = ROOT / 'gpu_suites' / 'catalog.json'

def catalog():
    return json.loads(CATALOG.read_text()) if CATALOG.exists() else {}

def resolve(suite_id, unit_id, operator):
    entry = catalog().get(suite_id, {}).get('units', {}).get(unit_id)
    if not entry or entry['operator'] != operator:
        raise ValueError('unknown suite/unit/operator combination')
    if entry.get('construction_policy') == 'a_workload_v1':
        if len(entry.get('members', [])) != 1 or entry['members'][0]['instance_id'] != entry.get('instance_id'):
            raise ValueError('Independent workload requires exactly one instance')
    return entry

def verify_files(entry, include_heldout=True):
    root = CATALOG.parent.resolve()
    for name, expected in entry['files'].items():
        if not include_heldout and Path(name).name=='heldout.json':continue
        p = (root / name).resolve()
        if root not in p.parents or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError('supplement snapshot integrity mismatch')

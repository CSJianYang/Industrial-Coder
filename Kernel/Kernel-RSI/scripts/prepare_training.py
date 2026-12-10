"""Prepare an auditable Kernel-RSI Qwen3.6-35B-A3B SFT run."""
import argparse
import errno
import hashlib
import json
from pathlib import Path
import shutil

import yaml

RECIPE = Path(__file__).resolve().parents[1] / 'training/qwen36'

def sha(path):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
        return h.hexdigest()

def load(p):
    return json.loads(p.read_text())

def save(p, data):
    p.write_text(json.dumps(data, indent=2) + '\n')


def validate_ledger(path, stats):
    seen = set()
    rows = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            entry = json.loads(line)
            session, count = entry["session_id"], entry["rows"]
            if (entry["status"] != "format_passed" or type(entry["correctness"]) is not int
                    or entry["correctness"] not in (0, 1) or type(count) is not int or count < 1
                    or not isinstance(session, str) or not session or session in seen):
                raise ValueError("Invalid selection in the SFT snapshot ledger")
            seen.add(session)
            rows += count
    if (len(seen), rows) != (stats["sessions"], stats["rows"]):
        raise ValueError("Snapshot manifest counts differ from the selected ledger")
    if "selected_ledger_sha256" in stats and sha(path) != stats["selected_ledger_sha256"]:
        raise ValueError("Snapshot ledger digest differs from the manifest")


def link_or_copy(source, target):
    source = source.resolve(strict=True)
    try:
        target.hardlink_to(source)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copyfile(source, target)


def stage_cache(source, run, stats, pins, config):
    audit = load(source / "token-audit.json")
    expected = {"status": "passed", "source_sha256": stats["sha256"], "source_rows": stats["rows"],
                "tokenizer_sha256": pins["tokenizer.json"], "chat_template_sha256": pins["chat_template.jinja"],
                "encoding_sha256": sha(run / "prepare/encoding.py"), "max_length": config["max_length"]}
    if any(audit.get(key) != value for key, value in expected.items()):
        raise ValueError("Prepared cache does not match the snapshot, tokenizer or encoder")
    files = {"input_ids.bin": "input_ids_sha256", "labels.bin": "labels_sha256", "index.json": "index_sha256",
             "probe-encoded.jsonl": "encoded_probe_sha256", "probe-original.jsonl": "original_probe_sha256",
             "source-map.json": "source_map_sha256"}
    for name, key in files.items():
        target = run / "prepare" / name
        link_or_copy(source / "prepare" / name, target)
        actual = sha(target)
        if key in audit and audit[key] != actual:
            raise ValueError(f"Prepared cache digest changed for {name}")
        if key not in audit and name not in ("probe-original.jsonl", "source-map.json"):
            raise ValueError(f"Prepared cache audit has no digest for {name}")
        audit[key] = actual
    save(run / "token-audit.json", audit)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('export', 'run', 'model', 'tokenizer', 'python-env'):
        p.add_argument('--'+name, required=True, type=Path)
    p.add_argument("--config", type=Path, default=RECIPE.parents[1] / "configs/qwen36-35b-a3b-sft.yaml")
    p.add_argument("--nodes", type=int)
    p.add_argument('--gpus-per-node', type=int)
    p.add_argument('--steps', type=int)
    p.add_argument('--pipeline-parallel-size', type=int, help='Override the recipe pipeline size')
    p.add_argument('--prepared-cache', type=Path, help='An earlier training directory with a matching token audit')
    a = p.parse_args()
    profile = yaml.safe_load(a.config.read_text())
    if profile.get('model_family') != 'Qwen3.6-35B-A3B':
        p.error('Expected a Qwen3.6-35B-A3B recipe')
    a.nodes = profile['topology']['nodes'] if a.nodes is None else a.nodes
    a.gpus_per_node = profile['topology']['gpus_per_node'] if a.gpus_per_node is None else a.gpus_per_node
    a.steps = profile['steps'] if a.steps is None else a.steps
    world = a.nodes * a.gpus_per_node
    if a.nodes < 1 or a.gpus_per_node < 1 or world not in (8, 32, 64) or a.steps < 1:
        p.error('Choose an 8-, 32-, or 64-GPU topology and a positive step count')
    trainer = dict(profile['trainer'])
    if a.pipeline_parallel_size is not None:
        trainer['pipeline_model_parallel_size'] = a.pipeline_parallel_size
    factors = [trainer[key] for key in ('pipeline_model_parallel_size', 'tensor_model_parallel_size',
        'context_parallel_size', 'expert_model_parallel_size', 'expert_tensor_parallel_size',
        'global_batch_size', 'micro_batch_size')]
    if any(type(value) is not int or value < 1 for value in factors):
        p.error('Parallel sizes and batch sizes must be positive integers')
    pipeline = trainer['pipeline_model_parallel_size']
    model_parallel = pipeline * trainer['tensor_model_parallel_size'] * trainer['context_parallel_size']
    expert_parallel = pipeline * trainer['expert_model_parallel_size'] * trainer['expert_tensor_parallel_size']
    if world % model_parallel or world % expert_parallel:
        p.error('Choose tensor, pipeline, context, and expert parallel sizes that divide the GPU world size')
    if trainer['global_batch_size'] % (trainer['micro_batch_size'] * (world // model_parallel)):
        p.error('Global batch size must be divisible by the micro batch size times data parallel size')
    source, out = a.export.resolve(), a.run.resolve()
    stats = load(source/'DATASET_MANIFEST.json')
    if (stats['target_model'] != 'Qwen3.6-35B-A3B' or stats['max_row_tokens'] > 262144
            or not 0 < stats['sessions'] <= stats['rows']
            or sha(source/'clean.sft.jsonl') != stats['sha256']):
        p.error('Frozen SFT snapshot failed validation')
    try:
        validate_ledger(source/'snapshot-ledger.jsonl', stats)
    except (OSError, ValueError, KeyError, TypeError) as error:
        p.error(str(error))
    pins = {n:sha(a.tokenizer / n) for n in ('tokenizer.json','chat_template.jinja')}
    if stats.get('source_format') == 'rollout' and (
            stats.get('tokenizer_sha256') != pins['tokenizer.json']
            or stats.get('chat_template_sha256') != pins['chat_template.jinja']):
        p.error('Tokenizer or chat template differs from the rollout export')
    if out.exists():
        p.error('Run directory already exists')
    temp = out.with_name(out.name+'.preparing')
    temp.mkdir(parents=True)
    try:
        run = temp/'training'
        shutil.copytree(RECIPE, run, ignore=shutil.ignore_patterns('__pycache__','*.pyc','runtime_preflight.py'))
        shutil.copy2(RECIPE/'runtime_preflight.py',temp/'runtime_preflight.py')
        for name in ('logs','hardware','output','runtime','telemetry','formal-task'):
            (run/name).mkdir()
        cfg = dict(trainer)
        cfg.update(model=str(a.model.resolve()), train_iters=a.steps,
                   cached_dataset=str(out/'training/prepare/index.json'), output_dir=str(out/'training/output'))
        save(run/'train-config.json',cfg)
        save(run/'topology.json',dict(nodes=a.nodes, gpus_per_node=a.gpus_per_node,
             python_env=str(a.python_env.resolve())))
        save(run/'pinned-export-tokenizer.json',pins)
        for name in ('clean.sft.jsonl','snapshot-ledger.jsonl'):
            link_or_copy(source/name,temp/name)
        save(temp/'DATASET_MANIFEST.json',{**stats,'actual_rows':stats['rows'],'clean_sha256':stats['sha256'],
             'selected_ledger_sha256':sha(temp/'snapshot-ledger.jsonl')})
        save(temp/'CODE_FINGERPRINT.json',{str(f.relative_to(temp)):sha(f)
             for f in [temp/'runtime_preflight.py', *run.rglob('*')] if f.is_file()})
        if a.prepared_cache is not None:
            stage_cache(a.prepared_cache.resolve(), run, stats, pins, cfg)
        temp.rename(out)
    except BaseException:
        shutil.rmtree(temp)
        raise
    print(json.dumps(dict(run=str(out),gpus=world,steps=a.steps,rows=stats['rows'],
                          submitted=False,entry=str(out/'training/node.sh'))))

if __name__ == '__main__':
    main()

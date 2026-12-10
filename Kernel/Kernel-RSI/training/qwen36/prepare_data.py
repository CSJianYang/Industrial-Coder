"""CPU-only encoding with the reference Qwen template and field loss masks."""
from __future__ import annotations

import array
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import time
from pathlib import Path

RUN = Path(__file__).resolve().parent
DATA = RUN.parent / 'clean.sft.jsonl'
MAX_LENGTH = 262144
OVERLAP = 32768


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    os.replace(tmp, path)


def main():
    with (RUN / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare()


def prepare():
    prep = RUN / 'prepare'
    prep.mkdir(exist_ok=True)
    if (prep / 'index.json').exists() and (RUN / 'token-audit.json').exists():
        audit = json.loads((RUN / 'token-audit.json').read_text())
        if audit.get('source_sha256') != sha(DATA):
            raise RuntimeError('Source changed; do not reuse the cache')
        files = {'input_ids.bin': 'input_ids_sha256', 'labels.bin': 'labels_sha256',
                 'index.json': 'index_sha256', 'encoding.py': 'encoding_sha256',
                 'source-map.json': 'source_map_sha256', 'probe-original.jsonl': 'original_probe_sha256',
                 'probe-encoded.jsonl': 'encoded_probe_sha256'}
        for name, key in files.items():
            if key not in audit and name in ('source-map.json', 'probe-original.jsonl'):
                continue
            if sha(prep / name) != audit[key]:
                raise RuntimeError('Prepared cache hash mismatch: ' + name)
        print(json.dumps({'status': 'verified_existing_cache', 'rows': audit['rows']}))
        return
    spec = importlib.util.spec_from_file_location('kgb_encoding', prep / 'encoding.py')
    if spec is None or spec.loader is None:
        raise RuntimeError('Encoding module unavailable')
    encoding = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoding)
    local_tokenizer = os.environ.get('KERNEL_RSI_TOKENIZER_PATH')
    if local_tokenizer:
        encoding.MODEL = Path(local_tokenizer).resolve()
        pins = json.loads((RUN/'pinned-export-tokenizer.json').read_text())
        if any(sha(encoding.MODEL/name) != expected for name, expected in pins.items()):
            raise ValueError('CPU preparation tokenizer differs from the audited export')
    encoding.initialize()
    records, source_map = [], []
    lengths, supervised_lengths = [], []
    source_rows = 0
    thinking_supervised_tokens = 0
    source_tokens = 0
    original_supervised = 0
    encoded_supervised = 0
    split_rows = 0
    skipped_empty_windows = 0
    offset = 0
    probe_candidates = []
    ids_path, labels_path = prep / 'input_ids.bin.tmp', prep / 'labels.bin.tmp'
    for temporary in (ids_path, labels_path, prep / 'probe-original.jsonl.tmp', prep / 'probe-encoded.jsonl.tmp'):
        temporary.unlink(missing_ok=True)
    with DATA.open() as source, ids_path.open('xb') as ids_file, labels_path.open('xb') as labels_file:
        for row_index, line in enumerate(source):
            raw = json.loads(line)
            canonical = encoding.canonical(raw)
            ids, labels, details = encoding.encode(canonical)
            thinking_supervised_tokens += details['thinking_supervised_tokens']
            if len(ids) != len(labels) or not ids or labels[0] != -100:
                raise RuntimeError('Invalid encoded lengths/start boundary')
            count = sum(v != -100 for v in labels)
            if not count:
                raise RuntimeError('Source row has no supervised tokens')
            if any(y != -100 and x != y for x, y in zip(ids, labels)):
                raise RuntimeError('Labels differ from input tokens')
            source_rows += 1
            source_tokens += len(ids)
            original_supervised += count
            lengths.append(len(ids))
            supervised_lengths.append(count)
            if len(ids) > MAX_LENGTH:
                split_rows += 1
            if row_index < 4 or row_index in (2781, 2782) or row_index % 350 == 0:
                probe_candidates.append((raw['id'], canonical, ids, labels))
            start = 0
            while True:
                end = min(start + MAX_LENGTH, len(ids))
                prefix = OVERLAP if start else 0
                window_ids = ids[start:end]
                window_labels = labels[start:end]
                window_labels[:prefix] = [-100] * min(prefix, len(window_labels))
                supervised = sum(y != -100 for y in window_labels)
                if supervised:
                    first, second = array.array('i', window_ids), array.array('i', window_labels)
                    if first.itemsize != 4:
                        raise RuntimeError('Native int32 writer unavailable')
                    first.tofile(ids_file)
                    second.tofile(labels_file)
                    records.append([offset, len(window_ids), supervised, prefix])
                    source_map.append({'source_row': row_index, 'record_id': raw['id'],
                        'start': start, 'end': end, 'masked_prefix': prefix,
                        'supervised_tokens': supervised})
                    offset += len(window_ids)
                    encoded_supervised += supervised
                else:
                    skipped_empty_windows += 1
                if end == len(ids):
                    break
                start = end - OVERLAP
            if source_rows % 100 == 0:
                write_json(RUN / 'prepare-progress.json', {'source_rows_encoded': source_rows,
                    'windows': len(records), 'source_tokens': source_tokens,
                    'supervised_tokens': original_supervised, 'at': time.time()})
    if original_supervised != encoded_supervised:
        raise RuntimeError('Sliding windows lost or duplicated supervised tokens')
    ids_path.rename(prep / 'input_ids.bin')
    labels_path.rename(prep / 'labels.bin')
    write_json(prep / 'index.json', {'format': 'int32 token offsets; records=[offset,length,supervised_tokens,masked_prefix_tokens]', 'records': records})
    write_json(prep / 'source-map.json', source_map)
    # Compare fast offset masks against the independent token-boundary implementation.
    probes = probe_candidates[:12]
    with (prep / 'probe-original.jsonl.tmp').open('w') as originals, (prep / 'probe-encoded.jsonl.tmp').open('w') as encoded:
        for record_id, canonical, ids, labels in probes:
            reference_ids, reference_labels, _ = encoding.encode_reference(canonical)
            if ids != reference_ids or labels != reference_labels:
                raise RuntimeError('Independent reference encoding differs')
            originals.write(json.dumps(canonical, ensure_ascii=False) + '\n')
            encoded.write(json.dumps({'id': record_id, 'input_ids': ids, 'labels': labels}) + '\n')
    for name in ['probe-original.jsonl', 'probe-encoded.jsonl']:
        (prep / (name + '.tmp')).replace(prep / name)
    ordered = sorted(lengths)
    assert thinking_supervised_tokens > 0
    audit = {'thinking_supervised_tokens': thinking_supervised_tokens, 'all_thinking_spans_supervised': True, 'status': 'passed', 'source_sha256': sha(DATA), 'source_rows': source_rows,
        'rows': len(records), 'split_source_rows': split_rows, 'max_length': MAX_LENGTH,
        'overlap_context': OVERLAP, 'source_tokens': source_tokens, 'total_tokens': offset,
        'supervised_tokens': encoded_supervised, 'masked_tokens': offset - encoded_supervised,
        'all_supervised_tokens_preserved_exactly_once': True,
        'max_window_length': max(r[1] for r in records),
        'source_length_percentiles': {str(q): ordered[min(len(ordered)-1, math.floor(len(ordered)*q))] for q in [0,.5,.9,.95,.99,1]},
        'skipped_zero_supervision_windows': skipped_empty_windows, 'probe_rows': len(probes),
        'encoded_probe_sha256': sha(prep / 'probe-encoded.jsonl'),
        'index_sha256': sha(prep / 'index.json'),
        'input_ids_sha256': sha(prep / 'input_ids.bin'),
        'labels_sha256': sha(prep / 'labels.bin'),
        'encoding_sha256': sha(prep / 'encoding.py'),
        'tokenizer_sha256': sha(encoding.MODEL / 'tokenizer.json'),
        'chat_template_sha256': sha(encoding.MODEL / 'chat_template.jinja'),
        'source_masks_preserved': True, 'training_launched': False, 'finished_at': time.time()}
    write_json(RUN / 'token-audit.json', audit)
    write_json(RUN / 'prepare-progress.json', {'status': 'passed', 'source_rows_encoded': source_rows,
        'windows': len(records), 'supervised_tokens': encoded_supervised, 'at': time.time()})
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()

"""Independent full-row native-tokenizer audit with vectorized reference masks."""
from pathlib import Path
import array
import ast
import collections
import copy
import hashlib
import importlib.util
import json
import math
import mmap
import os
import sys
import time
import traceback
import numpy as np

def reference_labels(ids,offsets,parts,flags):
    positions=np.asarray(offsets,dtype=np.int64)
    assert len(positions)==len(ids) and np.all(positions[:,1]>positions[:,0])
    bounds=np.cumsum([0]+[len(p) for p in parts],dtype=np.int64)
    first=np.searchsorted(bounds,positions[:,0],side='right')-1
    last=np.searchsorted(bounds,positions[:,1]-1,side='right')-1
    ignored=np.concatenate(([0],np.cumsum(np.logical_not(flags),dtype=np.int64)))
    allowed=ignored[last+1]==ignored[first]
    return np.where(allowed,np.asarray(ids,dtype=np.int64),-100)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()

def main():
    import torch
    ROOT=Path(os.environ['KGB_TRAINING_ROOT']);RUN=ROOT/'training'
    sys.path.insert(0,str(RUN))
    from synchronous_packing import SynchronousPackingDataset as PackingDataset
    from swift.model import get_model_processor
    from swift.template import get_template
    spec=importlib.util.spec_from_file_location('independent_encoding',RUN/'prepare/encoding.py')
    encoding=importlib.util.module_from_spec(spec);spec.loader.exec_module(encoding);encoding.initialize()
    audit=json.loads((RUN/'token-audit.json').read_text());cfg=json.loads((RUN/'train-config.json').read_text())
    from cli_config import validate_trainer_argv
    validate_trainer_argv(cfg)
    context_parallel_size=cfg['context_parallel_size']
    assert cfg['enable_thinking'] and cfg['preserve_thinking']
    # Match the real training entry: Swift's fallback slow Qwen2Tokenizer
    # rebuilds Unicode regexes and differs from tokenizer.json on combining marks.
    from pinned_tokenizer import install
    install(cfg['model'])
    for p,key in [(ROOT/'clean.sft.jsonl','source_sha256'),(RUN/'prepare/input_ids.bin','input_ids_sha256'),
                  (RUN/'prepare/labels.bin','labels_sha256'),(RUN/'prepare/index.json','index_sha256')]:assert sha(p)==audit[key]
    _,processor=get_model_processor(cfg['model'],model_type=cfg['model_type'],load_model=False,download_model=False,device_map='cpu')
    template=get_template(processor,template_type=cfg['template'],max_length=cfg['max_length'],truncation_strategy='raise',
                          padding_free=True,sequence_parallel_size=context_parallel_size,preserve_thinking=True,enable_thinking=True)
    template.set_mode('train');template.use_megatron=True;template.packing=True;tokenizer=template.tokenizer
    from transformers import PreTrainedTokenizerFast
    assert isinstance(tokenizer,PreTrainedTokenizerFast)
    tree=ast.parse((RUN/'entry.py').read_text());node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MappedRows')
    ns=dict(RUN=RUN,json=json,math=math,array=array,mmap=mmap)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(RUN/'entry.py'),'exec'),ns)
    dataset=ns['MappedRows'](context_parallel_size);windows=json.loads((RUN/'prepare/source-map.json').read_text());by_source=collections.defaultdict(list)
    for i,w in enumerate(windows):by_source[w['source_row']].append((i,w))
    stats=collections.Counter()
    ledger={}
    manifest_path=ROOT/'DATASET_MANIFEST.json'
    from_rollouts=manifest_path.is_file() and json.loads(manifest_path.read_text()).get('source_format')=='rollout'
    session_field='session_id' if from_rollouts else 'capture_session_id'
    alignments=('rollout_events',) if from_rollouts else ('exact','segment_targets_exact')
    for line in (ROOT/'snapshot-ledger.jsonl').open():
        item=json.loads(line)
        assert item['session_id'] not in ledger and item['status']=='format_passed'
        assert type(item['correctness']) is int and item['correctness'] in (0, 1)
        ledger[item['session_id']]=item
    source_hashes={}
    source_counts=collections.Counter()
    for index,line in enumerate((ROOT/'clean.sft.jsonl').open()):
        raw=json.loads(line)
        meta=raw['metadata']; sid=meta[session_field]
        assert sid in ledger and meta['assistant_alignment'] in alignments
        source_hashes.setdefault(sid,hashlib.sha256()).update(line.encode('utf-8'))
        source_counts[sid]+=1
        row=encoding.canonical(raw);text,parts,flags,_=encoding.render(row)
        baseline=tokenizer.apply_chat_template(row['messages'],tools=row['tools'],tokenize=False,preserve_thinking=True,enable_thinking=True,add_generation_prompt=False)
        assert text==baseline
        native=tokenizer(baseline,add_special_tokens=False,return_offsets_mapping=True)
        ids=native['input_ids'];offsets=native['offset_mapping'];labels=reference_labels(ids,offsets,parts,flags)
        assert labels[0]==labels[-1]==-100 and np.any(labels!=-100)
        # Original Python/bisect reference remains the calibration oracle.
        if index<12 or index%250==0:
            ref_ids,ref_labels,_=encoding.encode_reference(row)
            assert ids==ref_ids and np.array_equal(labels,ref_labels)
            stats['original_bisect_reference_rows']+=1
        for wi,w in by_source[index]:
            expected=labels[w['start']:w['end']].copy();expected[:w['masked_prefix']]=-100
            got=dataset[wi]
            assert got['input_ids']==ids[w['start']:w['end']] and np.array_equal(got['labels'],expected)
        positions=np.asarray(offsets,dtype=np.int64);starts=positions[:,0];ends=positions[:,1];position=0
        for part,flag in zip(parts,flags):
            end=position+len(part);lo=np.searchsorted(starts,position);hi=np.searchsorted(ends,end,side='right')
            if part.startswith('<think>\n') and part.endswith('\n</think>\n\n'):
                if flag:
                    assert hi>lo and np.array_equal(labels[lo:hi],np.asarray(ids[lo:hi]))
                    stats['thinking_spans_verified']+=1;stats['thinking_supervised_tokens']+=int(hi-lo)
                else:
                    assert meta.get('assistant_alignment')=='segment_targets_exact'
                    assert np.all(labels[lo:hi]==-100)
                    stats['inherited_thinking_spans_masked']+=1
            if not flag:assert np.all(labels[lo:hi]==-100)
            position=end
        definitions={x['function']['name'] for x in raw['tools']};calls={};results=set()
        for message in raw['messages']:
            if message['role']=='tool':
                identity=message['tool_call_id'];assert identity in calls and identity not in results
                assert message.get('content_mask') is True;results.add(identity);stats['tool_results_verified']+=1
            for call in message.get('tool_calls') or []:
                assert call['id'] not in calls and call['function']['name'] in definitions
                assert isinstance(call['function']['arguments'],dict);calls[call['id']]=call;stats['tool_calls_verified']+=1
        pending=set(calls)-results
        if pending:
            # Capture may end at a tool call or compaction boundary. Keep the
            # captured action, and require every missing reply to be at the tail.
            # The matching ledger entry supplies the session outcome.
            assert raw['messages'][-1]['role']=='assistant'
            assert pending.issubset({x['id'] for x in raw['messages'][-1].get('tool_calls',[])})
            stats['captured_tail_calls_without_reply']+=len(pending)
        stats['rows_checked']+=1
        if index%25==0:
            (ROOT/'RUNTIME_PREFLIGHT_PROGRESS.json').write_text(json.dumps(dict(at=time.time(),**stats)))
    assert stats['rows_checked']==audit['source_rows'] and len(dataset)==audit['rows']
    assert source_counts.keys()==ledger.keys()
    for sid, count in source_counts.items():
        assert count==ledger[sid]['rows']
        assert source_hashes[sid].hexdigest()==ledger[sid]['canonical_sha256']
        assert len(ledger[sid]['rollout_sha256' if from_rollouts else 'native_report_sha256'])==64

    assert stats['thinking_supervised_tokens']==audit['thinking_supervised_tokens']
    packed=PackingDataset(template,dataset,num_proc=1,packing_length=cfg['max_length'],packing_num_proc=1,strict=True)
    assert sorted(i for g in packed.packed_idx for i in g)==list(range(len(dataset)))
    assert max(packed.packed_length)<=cfg['max_length']
    micro_batch_size = cfg['micro_batch_size']
    groups = packed.packed_idx

    def check_collator(pack_groups):
        batch = [[dataset[i] for i in group] for group in pack_groups]
        expected_ids, expected_labels = [], []
        for pack in batch:
            for row in pack:
                expected_ids.extend(row['input_ids'])
                expected_labels.extend(row['labels'])
                n = (-len(row['input_ids'])) % 8
                expected_ids.extend([tokenizer.pad_token_id] * n)
                expected_labels.extend([-100] * n)
        output = template.data_collator(copy.deepcopy(batch), padding_to=8)
        actual_ids = output['input_ids'].flatten().numpy()
        actual_labels = output['labels'].flatten().numpy()
        assert np.array_equal(actual_ids[:len(expected_ids)], expected_ids)
        assert np.array_equal(actual_labels[:len(expected_labels)], expected_labels)
        assert np.all(actual_ids[len(expected_ids):] == tokenizer.pad_token_id)
        assert np.all(actual_labels[len(expected_labels):] == -100)
        assert len(actual_ids) <= cfg['max_length'] * len(pack_groups)
        stats['packed_batches_verified'] += 1
        stats['max_collated_tokens'] = max(stats['max_collated_tokens'], len(actual_ids))

    for offset in range(0, len(groups), micro_batch_size):
        check_collator(groups[offset:offset + micro_batch_size])
    if micro_batch_size > 1:
        longest = sorted(range(len(groups)), key=packed.packed_length.__getitem__,
                         reverse=True)[:micro_batch_size]
        assert len(longest) == micro_batch_size
        check_collator([groups[index] for index in longest])
    stats['micro_batch_size_checked'] = micro_batch_size
    report=dict(status='passed',at=time.time(),**stats,source_sha256=audit['source_sha256'],training_image_runtime=True,
        all_rows_independent_encoding_matches=True,actual_mmap_reader_verified=True,actual_swift_packing_and_collator_verified=True,
        thinking_labels_preserved=True,tool_results_and_prompts_not_supervised=True,no_truncation_or_dropped_rows=True,
        optimizer_or_gpu_forward_tested=False,training_submitted=True,torch_version=torch.__version__,python_version=sys.version,
        reference_mask_algorithm='native-offsets-vectorized-prefix-mask-calibrated-against-original-bisect')
    (ROOT/'RUNTIME_PREFLIGHT.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        ROOT=Path(os.environ['KGB_TRAINING_ROOT'])
        (ROOT/'RUNTIME_PREFLIGHT.json').write_text(json.dumps(dict(status='failed',at=time.time(),error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc()),indent=2))
        raise

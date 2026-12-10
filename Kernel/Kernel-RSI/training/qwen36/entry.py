"""Distributed Qwen3.6-35B-A3B MoE KGB SFT, with loss-preserving binary inputs and a longest-pack probe."""
import array
import copy
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import sys
import time
import torch
from synchronous_packing import SynchronousPackingDataset as PackingDataset
from swift.megatron.pipelines.train.sft import MegatronSft
from swift.megatron.trainers import MegatronTrainer

RUN=Path(__file__).resolve().parent
TRAIN_CONFIG=json.loads((RUN/'train-config.json').read_text())
from pinned_tokenizer import install as install_pinned_tokenizer
install_pinned_tokenizer(TRAIN_CONFIG['model'])
PROBE=os.environ.get('KGB_PROBE')=='1'
ART=RUN/'probe' if PROBE else RUN
RANK=int(os.environ['RANK'])
RESUMED_ITERATIONS=0


def save(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


class MappedRows:
    def __init__(self,cp):
        self.records=json.loads((RUN/'prepare/index.json').read_text())['records']
        self.cp=cp
        self.files=[(RUN/'prepare'/name).open('rb') for name in ('input_ids.bin','labels.bin')]
        self.maps=[mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) for f in self.files]
    def __len__(self):return len(self.records)
    def __getitem__(self,i):
        if i=='lengths':return [math.ceil(row[1]/(2*self.cp))*(2*self.cp) for row in self.records]
        off,n,supervised,prefix=self.records[i]
        values=[]
        for mm in self.maps:
            a=array.array('i');a.frombytes(mm[4*off:4*(off+n)]);values.append(a.tolist())
        ids,labels=values
        labels[:prefix]=[-100]*prefix
        assert labels[0]==-100 and sum(y!=-100 for y in labels)==supervised
        assert all(y==-100 or y==x for x,y in zip(ids,labels))
        return dict(input_ids=ids,labels=labels,length=n)


class AuditedTrainer(MegatronTrainer):
    def get_optimizer_and_scheduler(self):
        optimizer,scheduler=super().get_optimizer_and_scheduler()
        # Initialize the world NCCL communicator before activation/cache peaks.
        if not torch.distributed.is_initialized():
            raise RuntimeError('Distributed initialization missing before optimizer setup')
        world_probe=torch.ones(1,device=torch.cuda.current_device())
        torch.distributed.all_reduce(world_probe)
        if int(world_probe.item()) != torch.distributed.get_world_size():
            raise RuntimeError('World communicator warmup failed')
        del world_probe
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        save(ART/'hardware'/f'world-warmup-rank-{RANK}.json',dict(
            status='passed',world_size=torch.distributed.get_world_size(),
            allocated_gib=torch.cuda.memory_allocated()/2**30,
            reserved_gib=torch.cuda.memory_reserved()/2**30))
        assert self.args.train_iters > 0 and (not PROBE or self.args.train_iters == 2), self.args.train_iters
        assert self.args.model_type=='qwen3_5_moe'
        for key in ('tensor_model_parallel_size', 'pipeline_model_parallel_size',
                    'context_parallel_size', 'expert_model_parallel_size'):
            assert getattr(self.args,key)==TRAIN_CONFIG[key], f'Trainer did not honor {key}'
        assert self.config.num_moe_experts==256 and self.config.moe_router_topk==8
        if RANK==0:
            save(ART/'schedule-validation.json',dict(status='passed',fresh_base_model=True, initialized_from=self.args.model, optimizer_reset=True,
                model='Qwen3.6-35B-A3B',num_experts=self.config.num_moe_experts,
                experts_per_token=self.config.moe_router_topk,
                train_iters=self.args.train_iters,global_batch_size=self.args.global_batch_size,
                peak_lr=self.args.lr,min_lr=self.args.min_lr,decay=self.args.lr_decay_style,
                warmup_fraction=self.args.lr_warmup_fraction))
        return optimizer,scheduler
    def _determine_best_metric(self,*args,**kwargs):
        # No validation dataset is configured. There is no best metric to sync.
        metrics = args[0] if args else kwargs.get('metrics')
        if metrics is None and self.args.eval_iters == 0:
            return False
        # NCCL allocations bypass the torch allocator. Return unused cache first.
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        return super()._determine_best_metric(*args,**kwargs)
    def save_checkpoint(self):
        if not PROBE:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            return super().save_checkpoint()
    def train_step(self,*args,**kwargs):
        result=super().train_step(*args,**kwargs)
        metrics,grad_norm,successful=result
        norm=float(grad_norm)
        assert successful and math.isfinite(norm) and norm>0,(successful,norm)
        with (ART/'hardware'/f'updates-rank-{RANK}.jsonl').open('a') as f:
            f.write(json.dumps(dict(iteration=self.state.iteration+1,grad_norm=norm,
                optimizer_update_successful=True,time=time.time(),
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))+'\n')
        return result


class OpusSft(MegatronSft):
    def prepare_trainer(self):
        trainer=AuditedTrainer(self.args,self.template)
        global RESUMED_ITERATIONS
        if self.args.mcore_model:
            assert not PROBE and self.args.finetune is False
            assert not self.args.no_load_optim and not self.args.no_load_rng
            plan=json.loads((RUN/'RESUME_PLAN.json').read_text())
            expected=plan['checkpoint_evidence']['iteration']
            assert trainer.state.iteration==expected
            assert trainer.state.consumed_train_samples==expected*self.args.global_batch_size
            RESUMED_ITERATIONS=expected
            save(ART/'hardware'/f'resume-rank-{RANK}.json',dict(
                loaded_iteration=expected,consumed_train_samples=trainer.state.consumed_train_samples,
                checkpoint=self.args.mcore_model,optimizer_rng_load_requested=True))
        else:
            assert trainer.state.iteration==0 and trainer.state.consumed_train_samples==0
        return trainer
    def _prepare_dataset(self):
        cp=self.args.context_parallel_size
        audit=json.loads((RUN/'token-audit.json').read_text())
        assert audit['status']=='passed' and self.args.max_length==audit['max_length']
        assert sha(RUN/'prepare/index.json')==audit['index_sha256']
        if RANK==0:
            for name in ('input_ids','labels'):
                assert sha(RUN/'prepare'/f'{name}.bin')==audit[f'{name}_sha256']
        ds=MappedRows(cp)
        assert len(ds)==audit['rows'] and sum(row[1] for row in ds.records)==audit['total_tokens']
        if RANK==0:
            sys.path.insert(0,str(RUN/'prepare'))
            import encoding
            encoding.initialize()
            originals=[json.loads(l) for l in (RUN/'prepare/probe-original.jsonl').open()]
            assert sha(RUN/'prepare/probe-encoded.jsonl')==audit['encoded_probe_sha256']
            probes=[json.loads(l) for l in (RUN/'prepare/probe-encoded.jsonl').open()]
            assert len(originals)==len(probes)==audit['probe_rows']
            for obj,probe in zip(originals,probes):
                text,*_=encoding.render(obj)
                reference=self.template.tokenizer.apply_chat_template(obj['messages'],tools=obj['tools'],
                    tokenize=False,preserve_thinking=True,enable_thinking=True,add_generation_prompt=False)
                assert text==reference
                assert self.template.tokenizer.encode(text,add_special_tokens=False)==probe['input_ids']
                x,y,_=encoding.encode(obj)
                assert x==probe['input_ids'] and y==probe['labels']
        print('SYNCHRONOUS_PACKING_START',RANK,flush=True)
        packed=PackingDataset(self.template,ds,num_proc=1,packing_length=audit['max_length'],packing_num_proc=1,strict=True)
        print('SYNCHRONOUS_PACKING_DONE',RANK,len(packed),flush=True)
        flat=[i for group in packed.packed_idx for i in group]
        assert sorted(flat)==list(range(len(ds)))
        assert max(packed.packed_length)<=audit['max_length']
        full_packs=len(packed)
        assert full_packs > 0, full_packs
        full_max=max(packed.packed_length)
        gb=self.args.global_batch_size
        if PROBE:
            chosen=sorted(range(len(packed)),key=lambda i:packed.packed_length[i],reverse=True)[:2*gb]
            packed.packed_idx=[packed.packed_idx[i] for i in chosen]
            packed.packed_length=[packed.packed_length[i] for i in chosen]
            assert max(packed.packed_length)==full_max
        original_count=len(packed)
        repeat=(-original_count)%gb
        for i in range(repeat):
            packed.packed_idx.append(list(packed.packed_idx[i%original_count]))
            packed.packed_length.append(packed.packed_length[i%original_count])
        if not PROBE:
            assert len(packed)%gb == 0 and len(packed) >= full_packs
            if RANK==0:save(RUN/'pack-source-rows.json',packed.packed_idx)
        if RANK==0:
            save(ART/'packing.json',dict(full_corpus_packs=full_packs,full_corpus_max_pack=full_max,
                 epoch_packs=len(packed),repeated_packs=repeat,
                 repeated_source_rows=packed.packed_idx[original_count:],steps_per_epoch=len(packed)//gb,
                 longest_pack_probe=PROBE))
        original_collator=self.template.data_collator
        self._collated_batches=0
        def checked_collator(batch,**kwargs):
            self._collated_batches+=1
            verify=self._collated_batches<=8 or self._collated_batches%100==0
            if not verify:return original_collator(batch,**kwargs)
            flat=sum(batch,start=[]) if isinstance(batch[0],list) else batch
            expected_ids=[];expected_labels=[]
            for row in flat:
                expected_ids.extend(row['input_ids']);expected_labels.extend(row['labels'])
                extra=(-len(row['input_ids']))%(2*cp)
                expected_ids.extend([self.template.tokenizer.pad_token_id]*extra)
                expected_labels.extend([-100]*extra)
            result=original_collator(copy.deepcopy(batch),**kwargs)
            got_ids=result['input_ids'].flatten().tolist()
            got_labels=result['labels'].flatten().tolist()
            n=len(expected_ids)
            assert got_ids[:n]==expected_ids and got_labels[:n]==expected_labels
            assert len(got_ids)<=audit['max_length']*self.args.micro_batch_size and all(v==-100 for v in got_labels[n:])
            assert all(v==self.template.tokenizer.pad_token_id for v in got_ids[n:])
            save(ART/'hardware'/f'collator-rank-{RANK}.json',dict(batches_seen=self._collated_batches,
                 source_labels_preserved=True,padding_masked=True,last_batch_tokens=len(got_ids)))
            return result
        self.template.data_collator=checked_collator
        if RANK==0:
            save(ART/'runtime-data-audit.json',dict(rows=len(ds),packed_sequences=len(packed),
                 source_rows=audit['source_rows'],split_source_rows=audit['split_source_rows'],
                 max_packed_length=max(packed.packed_length),source_masks_preserved=True,
                 runtime_tokenizer_samples_verified=audit['probe_rows'],truncated_rows=0,dropped_rows=0,
                 full_corpus=not PROBE,context_parallel_size=cp,steps_per_epoch=len(packed)//gb))
            print('DATA_AUDIT_PASSED',flush=True)
        return packed,None


if __name__=='__main__':
    assert int(os.environ['WORLD_SIZE'])==int(os.environ['KERNEL_RSI_GPUS'])
    local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
    props=torch.cuda.get_device_properties(local)
    (ART/'hardware').mkdir(parents=True,exist_ok=True)
    save(ART/'hardware'/f'rank-{RANK}.json',dict(gpu=props.name,gib=props.total_memory/2**30,node=os.environ.get('HOSTNAME')))
    OpusSft().main()
    if RANK==int(os.environ['WORLD_SIZE'])-1:
        logs=[json.loads(l) for l in (ART/'output/logging.jsonl').read_text().splitlines() if l.strip()]
        steps=[r for r in logs if 'loss' in r and 'iteration' in r]
        assert steps and all(math.isfinite(float(r['loss'])) for r in steps)
        done,total=map(int,steps[-1]['iteration'].split('/'))
        assert done==total and done > 0 and (not PROBE or done == 2)
        updates={str(rank):sum(1 for _ in (ART/'hardware'/f'updates-rank-{rank}.jsonl').open()) for rank in range(int(os.environ['WORLD_SIZE']))}
        assert all(n>=done-RESUMED_ITERATIONS for n in updates.values())
        from control import fingerprint
        save(ART/'complete.json',dict(status='completed',steps=done,full_corpus=not PROBE,input_fingerprint=fingerprint(),
             source_masks_preserved=True,resumed_from_iteration=RESUMED_ITERATIONS,final_metrics=steps[-1],updates_per_rank=updates))

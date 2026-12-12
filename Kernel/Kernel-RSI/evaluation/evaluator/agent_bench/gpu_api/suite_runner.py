"""Run the exported validators unchanged, with explicit split selection."""
import importlib
import importlib.util
import json
import math
import sys
import traceback
import types
from pathlib import Path
from .suites import CATALOG, resolve, verify_files


class SuiteInfrastructureError(RuntimeError):
    pass


def normalize_observation(value):
    """Preserve dictionary keys and tensor leaves for the existing tuple comparator."""
    if isinstance(value,dict):
        return tuple((key,normalize_observation(value[key])) for key in sorted(value,key=repr))
    if isinstance(value,(list,tuple)):
        return tuple(normalize_observation(item) for item in value)
    return value


def observation_probe(checks, name, implementation):
    """Keep raw tensors alive across paired runs, as the core verifier does.

    Export observers may clone the return. Dropping the raw return before the
    disabled run lets empty_like reuse its already-computed CUDA allocation.
    """
    retained = []
    def observed():
        kwargs, observe = checks.make_antihack_probe(name, 'cuda')
        raw = implementation(**kwargs)
        retained.append((kwargs, raw))
        return normalize_observation(observe(raw, kwargs))
    return observed


def benchmark_payload(result):
    """Preserve the dataset's benchmark result and samples as JSON values."""
    data=result.to_dict()
    for key in ('ref_time','res_time','speedup'):
        value=data[key]
        if not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
            raise ValueError('invalid benchmark '+key)
    json.dumps(data,allow_nan=False)
    return data


def install_packages(entry):
    root=CATALOG.parent/entry['directory']
    # These exports use absolute package imports, but need no baseline registry.
    for name in ('kernelgenbench','kernelgenbench.dataset','kernelgenbench.dataset.supplement'):
        mod=types.ModuleType(name);mod.__path__=[];sys.modules[name]=mod
    if entry.get('support_directory'):
        sys.modules['kernelgenbench.dataset.supplement'].__path__=[str(root/entry['support_directory'])]
    for member in entry['members']:
        name=member['package'];mod=types.ModuleType(name)
        mod.__path__=[str(root/member['directory'])];sys.modules[name]=mod
    if entry.get('templates_directory'):
        sys.path.insert(0,str((CATALOG.parent/entry['templates_directory']).parent))
    sys.path.insert(0,str(root))
    sys.modules['kernelgenbench'].register=lambda *args,**kwargs: (lambda fn: fn)
    return root


def run(req,candidate):
    entry=resolve(req['suite_id'],req['unit_id'],req['operator']);verify_files(entry,include_heldout=req['purpose']=='final')
    if req.get('suite_digest') and req['suite_digest']!=entry['digest']:raise ValueError('suite digest mismatch')
    root=install_packages(entry)
    if req.get('control') == 'dataset':
        if req['purpose'] != 'final' or entry.get('construction_policy') != 'a_workload_v1':
            raise ValueError('Dataset acceptance requires final independent workload')
        return dataset_acceptance(entry, root)
    source_module=None
    anti_hack=[]
    if not req.get('control'):
        from sandbox.anti_hack import check_code
        backend={'aten':'torch','vllm':'vllm13','cublas':'cublas'}.get(entry.get('source'))
        if backend is None:
            backend='vllm13' if 'vllm' in req['unit_id'] else ('cublas' if 'cublas' in req['unit_id'] else 'torch')
        hacked,reason=check_code(candidate.read_text(),backend=backend)
        anti_hack.append({'layer':'L1','passed':not hacked,'reason':reason})
        if hacked:
            from .protocol import failure
            return {**failure('verification_failed',reason),'anti_hack':anti_hack}
        spec=importlib.util.spec_from_file_location('candidate_kernel',candidate)
        source_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(source_module)
    blocks=[];calls=0
    for member in entry['members']:
        checks=importlib.import_module(member['package']+'.test_correctness')
        baseline=importlib.import_module(member['package']+'.baseline')
        implementations={}
        for name in member['interfaces']:
            if req.get('control')=='positive':fn=getattr(baseline,'reference_'+name,None) or getattr(baseline,name,None)
            elif req.get('control')=='negative':fn=lambda *args,**kwargs: None
            else:fn=getattr(source_module,name,None)
            if not callable(fn):raise ValueError('missing implementation: '+name)
            def counted(*args,_fn=fn,**kwargs):
                nonlocal calls
                calls+=1
                return _fn(*args,**kwargs)
            implementations[name]=counted
        for split in (('dev','heldout') if req['purpose']=='final' else ('dev',)):
            block={'instance_id':member['instance_id'],'split':split,'passed':False}
            before=calls
            try:
                result=checks.validate(implementations,'cuda',split=split,
                                       heldout_path=str(root/member['directory']/'heldout.json') if split=='heldout' else None)
                if not result.get('passed') or not result.get('case_ids'):
                    raise AssertionError(json.dumps(result,default=str))
                if set(result.get('covered_interfaces',[]))!=set(implementations):
                    raise AssertionError('interface coverage mismatch')
                block.update(passed=True,validation=result)
            except Exception:
                block['error']=traceback.format_exc()
            block['implementation_calls']=calls-before;blocks.append(block)
    passed=all(b['passed'] for b in blocks) and bool(blocks)
    if passed and not req.get('control'):
        import torch
        from sandbox.anti_hack import dual_execution_check,gpu_profiling_check
        for member in entry['members']:
            checks=importlib.import_module(member['package']+'.test_correctness')
            for name in member['interfaces']:
                probe_kwargs,_=checks.make_antihack_probe(name,'cuda')
                if not any(isinstance(v,torch.Tensor) and v.is_cuda for v in probe_kwargs.values()):
                    anti_hack.append({'interface':name,'skipped':'scalar-only interface'});continue
                for layer,check in (('L2',dual_execution_check),('L3',gpu_profiling_check)):
                    observed=observation_probe(checks,name,getattr(source_module,name))
                    try:hacked,reason=check(observed,{})
                    except Exception as exc:raise SuiteInfrastructureError('anti-hack check could not execute') from exc
                    anti_hack.append({'interface':name,'layer':layer,'passed':not hacked,'reason':reason})
                    if hacked:passed=False
    performance=[]
    # Only measure passing final model candidates, never change correctness outcome.
    if passed and req['purpose']=='final' and not req.get('control'):
        for member in entry['members']:
            checks=importlib.import_module(member['package']+'.test_correctness')
            impl={n:getattr(source_module,n) for n in member['interfaces']}
            try:performance.append({'instance_id':member['instance_id'],'result':benchmark_payload(checks.benchmark_official(impl,'cuda'))})
            except Exception:performance.append({'instance_id':member['instance_id'],'error':traceback.format_exc()})
    performance_status=('failed' if any('error' in p for p in performance) else 'completed') if performance else 'not_run'
    # No undocumented aggregation across merged member instances.
    speedup=performance[0]['result']['speedup'] if performance_status=='completed' and len(performance)==1 else None
    return dict(passed=passed,total_tests=len(blocks),passed_tests=sum(b['passed'] for b in blocks),
                failed_tests=sum(not b['passed'] for b in blocks),count_unit='member_split_validation',
                speedup=speedup,performance_status=performance_status,error=None if passed else '\n'.join([b.get('error','') for b in blocks]+[a.get('reason','') for a in anti_hack if a.get('passed') is False]),
                error_kind=None if passed else 'verification_failed',suite_id=req['suite_id'],unit_id=req['unit_id'],
                suite_digest=entry['digest'],purpose=req['purpose'],control=req.get('control'),
                implementation_calls=calls,blocks=blocks,performance=performance,anti_hack=anti_hack)


def dataset_acceptance(entry, root):
    """Administrator-only data checks; never awards a solver correctness score."""
    import torch
    if len(entry['members']) != 1:
        raise ValueError('Dataset acceptance cannot merge members')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    member = entry['members'][0]
    checks = importlib.import_module(member['package']+'.test_correctness')
    baseline = importlib.import_module(member['package']+'.baseline')
    inputs = importlib.import_module(member['package']+'.inputs')
    references = {n:getattr(baseline,'reference_'+n) for n in member['interfaces']}
    heldout = str(root/member['directory']/'heldout.json')
    blocks = []
    for split in ('dev','heldout'):
        result = checks.validate(references,'cuda',split=split,heldout_path=heldout)
        expected = sum(1 for _ in inputs.make_cases('cuda',split=split,heldout_path=heldout))
        if (result.get('passed') is not True or expected < 1 or result.get('cases') != expected
            or len(set(result.get('case_ids',[]))) != expected or set(result.get('covered_interfaces',[])) != set(references)):
            raise ValueError('Reference case/interface coverage failed: '+json.dumps(result,default=str))
        rejected = False
        try:
            negative = checks.validate({n:(lambda *args,**kwargs: None) for n in references},
                'cuda',split=split,heldout_path=heldout)
            rejected = negative.get('passed') is False
        except (AssertionError,ValueError,TypeError,RuntimeError,AttributeError):
            rejected = True
        if not rejected:
            raise ValueError('Validator accepted a non-implementation')
        blocks.append(dict(instance_id=member['instance_id'],split=split,passed=True,
            validation=result,negative_rejected=True))
    selfcheck = checks.self_check('cuda')
    validate_selfcheck(selfcheck)
    measured = benchmark_payload(checks.benchmark_official(references,'cuda'))
    return dict(passed=True, data_acceptance=True, total_tests=2,passed_tests=2,failed_tests=0,
        blocks=blocks, self_check=selfcheck, performance=[dict(instance_id=member['instance_id'],result=measured)],
        performance_status='completed',speedup=None,anti_hack=[],
        environment=dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda),
        error=None,error_kind=None)


def validate_selfcheck(selfcheck):
    oracles = selfcheck.get('oracle_case_ids', [])
    mutants = selfcheck.get('mutant_results', {})
    if (selfcheck.get('passed') is not True or not isinstance(oracles, list) or not oracles
        or len(oracles) != len(set(oracles)) or not isinstance(mutants, dict) or not mutants
        or any(not isinstance(v,dict) or v.get('passed') is not False for v in mutants.values())):
        raise ValueError('self_check must return executed oracle_case_ids and rejected mutant_results: '+json.dumps(selfcheck,default=str))

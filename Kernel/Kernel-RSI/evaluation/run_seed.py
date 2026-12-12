"""Evaluate one published seed instance using the original native suite runner."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instance',help='HF instance_id (task ID) or versioned source instance ID')
    parser.add_argument('--candidate',type=Path,help='Python source exporting every declared interface')
    parser.add_argument('--purpose',choices=['iteration','final'],default='final')
    parser.add_argument('--control',choices=['positive','negative'],help='Reference or non-implementation diagnostic, not a model score')
    parser.add_argument('--output',type=Path,default=Path('result.json'))
    parser.add_argument('--describe',action='store_true')
    parser.add_argument('--list',action='store_true')
    args=parser.parse_args()
    rows=json.loads((ROOT/'INSTANCE_MAP.json').read_text())
    if args.list:
        for row in rows:print(row['instance_id'],row['operator'],sep='\t')
        return
    selected=[r for r in rows if args.instance in (r['instance_id'],r['source_instance_id'])]
    if len(selected)!=1:parser.error('Specify one known --instance from INSTANCE_MAP.json')
    row=selected[0]
    if args.describe:
        print(json.dumps(row,ensure_ascii=False,indent=2));return
    if bool(args.candidate)==bool(args.control):parser.error('Choose exactly one of --candidate or --control')
    if args.candidate and not args.candidate.is_file():parser.error('Candidate file does not exist')
    sys.path[:0]=[str(ROOT/'evaluator'),str(ROOT/'evaluator/src')]
    import torch
    if not torch.cuda.is_available():raise SystemExit('A CUDA GPU is required; CPU checks cannot produce a comparable GPU score.')
    from agent_bench.gpu_api.suite_runner import run
    request=dict(suite_id=row['suite_id'],unit_id=row['unit_id'],operator=row['operator'],
                 suite_digest=row['suite_digest'],purpose=args.purpose,control=args.control)
    result=run(request,args.candidate.resolve() if args.candidate else ROOT/'unused-control-candidate.py')
    result['instance_id']=row['instance_id']
    result['environment']=dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result.get(k) for k in ['instance_id','passed','speedup','performance_status','control']}))
    if not result.get('passed'):raise SystemExit(1)

if __name__=='__main__':main()

"""Measure recoverable ordering errors after freezing arithmetic and sourced slots."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from time import process_time

import torch
from experiment_queue import atomic
import train_tat_plan_v124 as v
from audit_tat_evidence_v120 import OPS

def permutations_report(net,rows):
    q,x,m,y=v.data(rows)
    select=v.tops(x[:,:,2]+x[:,:,6]+10*y,m)
    preds=net(q,x,select)
    count=Counter()
    for i,r in enumerate(rows):
        shape=[int(z[i].argmax()) for z in preds[:4]]
        slots=[int(select[i,int(z[i].argmax())]) for z in preds[4:]]
        count['cases']+=1
        if shape!=r[4]:
            count['wrong_shape_or_scale']+=1;continue
        if Counter(slots)==Counter(r[5]):
            if slots!=r[5]:count['same_multiset_wrong_order']+=1
        else:
            count['wrong_multiset']+=1
        op1,op2=[OPS[v.OPS_T[k]] for k in shape[:2]]
        def right(combo):
            a,b,c=[r[6][j] for j in combo]
            try:
                sub=op1(a,b)
                val=op2(c,sub) if shape[2] else op2(sub,c)
            except ZeroDivisionError:return False
            return abs((100 if shape[3] else 1)*val-r[7])<=Fraction(1,200)
        if not right(slots):
            if any(right(z) for z in set(permutations(slots))):count['order_only_answer_repair']+=1
            if any(right(z) for z in __import__('itertools').product(select[i].tolist(),repeat=3)):
                count['pointer_answer_repair_upper_bound']+=1
    return dict(count)

def panel(path,fold=0):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=v.PIN['train']:raise ValueError('wrong corpus')
    rows=json.loads(raw,parse_float=str)
    part=lambda r:int(v.table_tag(r)[:8],16)%3
    training=[r for r in rows if part(r)!=fold]
    ids={r['table']['uid'] for r in training}
    return v.pack([r for r in rows if part(r)==fold and r['table']['uid'] not in ids],
                  {v.canon(q['question']) for r in training for q in r['questions']})

def main(a):
    t=process_time()
    torch.set_num_threads(a.threads)
    rows=panel(a.source)
    result={}
    for seed in (37,83):
        folder=a.state/f'{a.prefix}-{seed}'
        path=folder/'weights.pt'
        rec=json.loads((folder/'result.json').read_bytes())
        if sha256(path.read_bytes()).hexdigest()!=rec['weights_sha256']:raise ValueError('frozen weights changed')
        if a.prefix.startswith('v126'):
            from train_tat_conditional_v126 import Conditional
            net=Conditional()
        else:
            net=v.Model()
        net.load_state_dict(torch.load(path,weights_only=True));net.eval()
        with torch.inference_mode():result[str(seed)]=permutations_report(net,rows)
    want=min(z.get('pointer_answer_repair_upper_bound',0) for z in result.values())
    atomic(a.out,dict(results=result,minimum_repairable=want,cpu_seconds=process_time()-t,
         scope='oracle diagnostic on fold0; not achieved accuracy or evidence of generalization'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('out','state','source'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--prefix',choices=('v124-plan-f0','v126-conditional-f0'),required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    main(p.parse_args())

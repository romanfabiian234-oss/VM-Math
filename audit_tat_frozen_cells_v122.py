"""Evaluate the unchanged V121 arms on pinned TAT-QA TEST gold, not dev."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import torch
from torch import nn

from audit_tat_evidence_v120 import PIN,canon,table_tag
from experiment_queue import atomic
from probe_tat_cells_v121 import examples,pack,BUDGET

TEST='c4d08418359c1d76468dec420ee748a37f48c06b63cb8ec2766f19d5d314b597'

def run(a):
    t=process_time();torch.set_num_threads(a.threads)
    source={}
    for split,h in dict(PIN,test_gold=TEST).items():
        raw=(a.data/f'{split}.json').read_bytes()
        if sha256(raw).hexdigest()!=h:raise ValueError('wrong pinned corpus bytes')
        source[split]=json.loads(raw,parse_float=str)
    prior=source['train']+source['dev']
    test=examples(source['test_gold'],({table_tag(r) for r in prior},{r['table']['uid'] for r in prior},
                               {canon(q['question']) for r in prior for q in r['questions']}))
    if len(test)<25:
        atomic(a.out,dict(held=len(test),scope='test cohort too small',pass_gate=False,
                          test_sha256=TEST,cpu_seconds=process_time()-t));return
    results={}
    for arm in ('typed','untyped'):
        x,m,y=pack(test,arm)
        for seed in (37,83):
            root=a.state/f'v121-{arm}-{seed}'
            receipt=json.loads((root/'result.json').read_bytes())
            w=root/'weights.pt'
            if sha256(w.read_bytes()).hexdigest()!=receipt['weights_sha256']:
                raise ValueError('changed model weights')
            net=nn.Sequential(nn.Linear(9,12),nn.Tanh(),nn.Linear(12,1)).eval()
            net.load_state_dict(torch.load(w,weights_only=True))
            def full(z):
                loc=z.masked_fill(~m,-1e9).argsort(descending=True,stable=True)[:,:BUDGET]
                return int(y.gather(1,loc).sum(1).eq(y.sum(1)).sum())
            with torch.inference_mode():
                results[f'{arm}-{seed}']=dict(rank=full(net(x).squeeze(-1)),lexical=full(x[:,:,4]+x[:,:,5]),
                                             weights_sha256=receipt['weights_sha256'])
    success=all(results[f'typed-{s}']['rank']>=max(results[f'untyped-{s}']['rank']+3,
                       results[f'typed-{s}']['lexical']) for s in (37,83))
    atomic(a.out,dict(held=len(test),held_tables=len({c for _,_,c in test}),results=results,
                      test_sha256=TEST,pass_gate=success,cpu_seconds=process_time()-t,
                      scope='test score is all required cells retained in top four, not program/answer accuracy'))

if __name__=='__main__':
    p=ArgumentParser()
    for path in ('out','state','data'):p.add_argument('--'+path,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    run(p.parse_args())

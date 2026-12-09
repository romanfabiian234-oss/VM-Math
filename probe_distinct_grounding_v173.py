"""Frozen source-vocabulary/control diagnosis; not a new transfer test."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import torch
from experiment_queue import atomic
from train_clause_scope_v159 import digest, read
from train_distinct_grounding_v170 import Net, SEEDS, inputs, predict, rows

def main(a):
    fit=list(rows(False)); held=list(rows(True))
    vocab={w for r,*_ in fit for w in r if not w.isdigit()}
    fit_seen={tuple(r[0]) for r in fit}
    controls={'train':fit, 'held':held}
    report={}
    for panel,data in controls.items():
        x,ln,slots,v=inputs(data)
        by={}
        for arm,seed in product(('joint','factor'),SEEDS):
            p=a.state/f'v170-{arm}-{seed}';w=p/'weights.pt'
            if digest(w)!=read(p/'result.json')['weights_sha256']:
                raise ValueError('weights changed')
            net=Net(v).eval();net.load_state_dict(torch.load(w,weights_only=True))
            with torch.inference_mode():
                card,ptr,rank=(t.tolist() for t in predict(arm,*net(x,ln,slots)))
            c=Counter()
            for row,g,j,z in zip(data,card,ptr,rank,strict=True):
                tokens,q,state,_,family,*_=row
                c['cardinality']+=g==state
                c['pointer']+=j==q
                c['rank_given_unique']+=q==z and state==1
                c[f'family_{family}_rank']+=q==z and state==1
            by[f'{arm}-{seed}']=dict(c)
        oo=Counter()
        for words,_,_,_,f,*_ in data:
            oov=sum(not w.isdigit() and w not in vocab for w in words)
            oo[f'family_{f}_tokens']+=sum(not w.isdigit() for w in words)
            oo[f'family_{f}_oov']+=oov
        report[panel]=dict(rows=len(data),ood_lexical=dict(oo),results=by,unique_rows=sum(r[2]==1 for r in data))
    atomic(a.out,dict(report=report,exact_text_overlap=sum(tuple(r[0]) in fit_seen for r in held),
                      scope='In-sample controls vs frozen authored holdout; cannot attribute errors to OOV causally.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--state',type=Path,required=True);p.add_argument('--threads',type=int,required=True,choices=(1,))
    a=p.parse_args();torch.set_num_threads(a.threads);main(a)

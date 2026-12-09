"""Frozen V178 in-sample probe, not generalization evidence."""
import argparse
from collections import Counter
from pathlib import Path

import torch
from audit_distractor_training_v177 import augment
from audit_grounded_dag_v79 import plan,tree
from experiment_queue import atomic,read
from train_distractor_grounding_v178 import h
from train_neural_grounded_dag_v79 import load_model,score_row
from neural_grounded_dag_v79 import collate
from vm_gsm8k_grounded_dag_v79 import SOURCE_PATH,training_rows

def main(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    state=a.out.parent
    data=[augment(r) for r in training_rows(SOURCE_PATH,127,False)]
    data=[r for r in data if r]
    out={}
    for arm in ('control','changed'):
        for seed in (37,83):
            root=state/f'v178-distractor-{arm}-{seed}'
            w=root/'weights.npz'; result=read(root/'result.json')
            if h(w)!=result['weights_sha']:raise ValueError('frozen digest mismatch')
            net,meta=load_model(w)
            if meta['variant']!=arm or meta['seed']!=seed:raise ValueError('frozen contract mismatch')
            c=Counter()
            for item in data:
                for ctx in ('control','changed'):
                    y=score_row(net,item[ctx])
                    n=int(collate([item[ctx]])['num_mask'].sum())
                    guess=plan(y['path'],n)
                    gold=plan(item[ctx+'_path'],n)
                    if gold is None:raise ValueError('training reference invalid')
                    c[ctx+'_exact_tree']+=tree(guess)==tree(gold)
                    c[ctx+'_first_op']+=guess is not None and guess[0][0]==gold[0][0]
                    c[ctx+'_first_sources']+=guess is not None and guess[0][1:]==gold[0][1:]
                    c[ctx+'_right_depth']+=guess is not None and len(guess)==len(gold)
            out[f'{arm}-{seed}']=dict(c)
    atomic(a.out,dict(rows=len(data),out=out,scope='In-sample diagnosis only, no new training or threshold selection.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);main(p.parse_args())

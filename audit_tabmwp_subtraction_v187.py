"""Frozen feature intervention. Not an independent sample or new model."""
import argparse
from pathlib import Path
import torch
from experiment_queue import atomic,read
from tabmwp_subtraction_v184 import load
from train_tabmwp_subtraction_v185 import Net,encode,score,h,SEEDS

def main(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    req=read(a.admission); rows, actual=load(a.source,True)
    if actual!=req['test']:raise ValueError('test digest mismatch')
    x,y,v,z=encode(rows);q,f,c,n,o=x
    tests=dict(native=x,without_explicit_overlap=(q,f,c,n,torch.zeros_like(o)),
               only_explicit_overlap=(torch.zeros_like(q),f,c,n,o))
    # Shape-preserving counterfactual exposes dependence on the question embedding while retaining its derived overlap.
    tests['rotated_question_embedding']=(q.roll(1,0),f,c,n,o)
    out={}
    for s in SEEDS:
        root=a.out.parent/f'v185-subtract-question-{s}';w=root/'weights.pt'
        if h(w)!=read(root/'result.json')['weights_sha']:raise ValueError('frozen weights changed')
        model=Net().eval();model.load_state_dict(torch.load(w,weights_only=True))
        with torch.inference_mode():
            out[str(s)]={k:score(model(*v0),y,v,z) for k,v0 in tests.items()}
    atomic(a.out,dict(out=out,n=len(rows),scope='Single held-panel frozen feature interventions; no fit, no causal interpretation outside this architecture and panel.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--admission',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);main(p.parse_args())

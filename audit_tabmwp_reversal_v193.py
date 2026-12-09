"""Frozen orientation bounds and template sensitivity, no new fit."""
import argparse
from collections import Counter
import json
from pathlib import Path
import torch
from experiment_queue import atomic,read
from tabmwp_reversal_v190 import pack
from train_tabmwp_reversal_v191 import Net,SEEDS,digest,feats,predict

def main(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    data,sources,sc=pack(a.source)
    if json.loads(json.dumps(sc))!=read(a.admission):raise ValueError('sealed input altered')
    rows=data['held']; x,y,v,answers=feats(rows)
    trial=read(a.out.parent/'v192-tabmwp-reversal-eval.json')
    outputs={}
    for arm in ('direct','factor'):
        for seed in SEEDS:
            root=a.out.parent/f'v191-{arm}-{seed}';w=root/'weights.pt'; proof=read(root/'result.json')
            if digest(w)!=proof['weights_sha']:raise ValueError('weights changed')
            net=Net().eval();net.load_state_dict(torch.load(w,weights_only=True))
            with torch.inference_mode():
                z=net(*x); chosen=predict(z,arm)
                idx=torch.arange(len(y)); left,right=y.unbind(1)
                if arm=='factor':
                    d=z[idx,left,1]-z[idx,right,1]
                else:
                    d=z[idx,left,0]+z[idx,right,1]-z[idx,right,0]-z[idx,left,1]
                native=(chosen==y).all(1)
                nset=(chosen.sort(1).values==y.sort(1).values).all(1)
            tally=Counter(); pair={}
            for r,ok,valid,margin in zip(rows,native.tolist(),nset.tolist(),d.tolist(),strict=True):
                family=r['family']; k=(family,r['gid'])
                tally[f'family_{family}_native']+=ok
                tally[f'family_{family}_set']+=valid
                tally[f'family_{family}_oracle_direction']+=margin>1e-8
                tally[f'family_{family}_oracle_ties']+=abs(margin)<=1e-8
                pair[k]=pair.get(k,True) and margin>1e-8
            for (family,_),ok in pair.items():tally[f'family_{family}_oracle_both']+=ok
            outputs[f'{arm}-{seed}']=dict(tally)
    atomic(a.out,dict(results=outputs,rows=len(rows),follow_on=('independent confirmation needed' if trial['advance'] else 'no promotion; bound whether direction or missing set is first blocker'),
                      scope='Frozen oracle direction sees the correct unordered cell set, not valid model performance.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--admission',type=Path,required=True);p.add_argument('--threads',type=int,choices=(1,),required=True);main(p.parse_args())

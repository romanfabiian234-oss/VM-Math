"""Frozen decomposition: is raw grounding blocked by ranking or abstention?"""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import torch
from experiment_queue import atomic
from train_raw_quantity_v165 import Model, SEEDS, data, digest, encode, read

def run(a):
    rows=data(True)
    x,ln,num,role,pick=encode(rows)
    if a.mode=='diag':
        result=read(a.state/'v168-grounding-rejection.json')['results']
        summary={k:dict(recoverable=v['oracle_unique_pointer']-v['native_pointer'],
                        native_nonunique=v['native_nonunique'],
                        wrong_ranking_unique=v['true_unique_total']-v['forced_pointer_on_true_unique'])
                 for k,v in result.items()}
        atomic(a.out,dict(summary=summary,scope='Old held set, no tuning or new quality claim.'))
        return
    result={}
    for arm,seed in product(('plain','provenance'),SEEDS):
        p=a.state/f'v165-raw-{arm}-{seed}';w=p/'weights.pt'
        if digest(w)!=read(p/'result.json')['weights_sha256']:raise ValueError('modified frozen weights')
        model=Model().eval();model.load_state_dict(torch.load(w,weights_only=True))
        with torch.inference_mode():
            scores,status=model(x,ln,num)
            native=scores.argmax(1).tolist()
            forced=(status.argmax(1)+1).tolist()
            live=(status>0).tolist()
        stats=Counter()
        for gold,q,f,ls,row in zip(pick.tolist(),native,forced,live,rows,strict=True):
            oracle=f if gold else 0
            ic=[j+1 for j,l in enumerate(ls) if l]
            cutoff=ic[0] if len(ic)==1 else 0
            stats['native_pointer']+=q==gold
            stats['oracle_unique_pointer']+=oracle==gold
            stats['fixed_status_pointer']+=cutoff==gold
            stats['true_unique_total']+=gold>0
            stats['forced_pointer_on_true_unique']+=bool(gold) and f==gold
            stats['native_unique']+=bool(gold) and q==gold
            stats['native_nonunique']+=not gold and q==0
            stats['wrong_rank_in '+row[5]]+=bool(gold) and f!=gold
        result[f'{arm}-{seed}']=dict(stats)
    delta=min(v['forced_pointer_on_true_unique']-v['native_unique'] for v in result.values())
    atomic(a.out,dict(results=result,rows=len(rows),minimum_unique_gain=delta,scope='Oracle uniqueness and fixed logit threshold; not a deployable improvement.'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--state',type=Path,required=True)
    p.add_argument('--mode',choices=('eval','diag'),required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    a=p.parse_args();torch.set_num_threads(a.threads);run(a)

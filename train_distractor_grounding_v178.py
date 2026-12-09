"""Scratch matched numeric distractor vs text-only control, train-only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from experiment_queue import atomic,read
from train_clause_scope_v159 import save
from train_neural_grounded_dag_v79 import SCHEMA,draw,objective
from neural_grounded_dag_v79 import Model,collate,targets
from vm_gsm8k_grounded_dag_v79 import SOURCE_PATH,training_rows
from audit_distractor_training_v177 import augment

STEPS=250
def h(p):return sha256(p.read_bytes()).hexdigest()

def main(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    root=a.out.parent;root.mkdir(parents=True,exist_ok=True)
    cohort=[(r['id'],augment(r)) for r in training_rows(SOURCE_PATH,127,False)]
    cohort=[(i,r) for i,r in cohort if r is not None]
    seal=sha256(json.dumps(cohort,sort_keys=True).encode()).hexdigest()
    scope=read(a.scope)
    if scope['seal']!=seal or not scope['fit_ready']: raise ValueError('train transformation not qualified')
    torch.manual_seed(a.seed)
    net=Model('neutral',allow_same_ref=True)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    cfg=dict(schema=SCHEMA,arm='neutral',allow_same_ref=True,seed=a.seed,steps=STEPS,variant=a.variant,seal=seal,script_sha=h(Path(__file__)))
    ck=root/'resume.pt';start=0
    if ck.is_file():
        prev=torch.load(ck,weights_only=True)
        if prev['cfg']!=cfg:raise ValueError('resume mismatch')
        net.load_state_dict(prev['model']);opt.load_state_dict(prev['opt']);torch.set_rng_state(prev['rng']);start=prev['step']
    for step in range(start+1,STEPS+1):
        batch=[cohort[i][1] for i in draw(a.seed,step,len(cohort))]
        arm=a.variant if step%3 else 'control'
        x=collate([r[arm] for r in batch])
        y=targets([r[arm+'_path'] for r in batch],x['num_mask'],allow_same_ref=True)
        loss,m=objective(net(**x),y)
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
        if step%50==0:
            save(ck,dict(cfg=cfg,step=step,model=net.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state()))
    w=root/'weights.npz'
    tmp=w.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in net.state_dict().items()})
    tmp.replace(w)
    atomic(a.out,dict(config=cfg,weights_sha=h(w),checkpoint_sha=h(ck),rows=len(cohort),parameters=sum(x.numel() for x in net.parameters())))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,required=True,choices=(1,));p.add_argument('--seed',type=int,required=True,choices=(37,83))
    p.add_argument('--variant',choices=('control','changed'),required=True)
    main(p.parse_args())

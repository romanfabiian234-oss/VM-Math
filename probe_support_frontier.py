"""Matched shortlist intervention and independent frozen audit on natural evidence."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import torch
from torch import nn

from audit_hotpot_numeric_v113 import packet, tidy
from experiment_queue import atomic
from learned_arithmetic_chain import save
import train_hotpot_support_pair_v114 as support


def cohort(rows):
    return ({tidy(d) for row in rows if (p:=packet(row)) is not None for d,_ in p[1]},
            {tidy(row['question']) for row in rows})

def tensors(rows, reference, k):
    support.K=k  # one shortlist size at a time in this single-process probe
    titles,questions=cohort(reference)
    return support.pack([p for r in rows if (p:=support.features(r,titles,questions)) is not None],
                        'bridge')

def model():
    return nn.Sequential(nn.Linear(support.F,12),nn.Tanh(),nn.Linear(12,1))

def stats(net, tensors):
    x,m,y=tensors
    if len(y)<50:
        raise ValueError('insufficient scored questions')
    with torch.inference_mode():
        predicted=net(x).squeeze(-1).masked_fill(~m,-1e9).argmax(-1)
    return dict(exact=int(predicted.eq(y).sum()),total=len(y),oracle=int(y.ge(0).sum()))

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def run(a):
    start=time.process_time()
    torch.set_num_threads(a.threads)
    old=support.pages(a.prior)
    dev=support.pages(a.dev)['validation']
    a.out.mkdir(parents=True,exist_ok=True)
    if a.mode=='fit':
        torch.manual_seed(a.seed)
        x,m,y=tensors(old['train'],old['validation']+dev,a.k)
        keep=y.ge(0)
        x,m,y=x[keep],m[keep],y[keep]
        if len(y)<50:
            raise ValueError('insufficient train support pairs')
        net=model(); opt=torch.optim.AdamW(net.parameters(),lr=.01)
        ck=a.out/'resume.pt'
        contract=dict(k=a.k,seed=a.seed,steps=220,prior=digest(a.prior/'page-receipt.json'),
                      dev=digest(a.dev/'page-receipt.json'),code=digest(Path(__file__)),
                      features=digest(Path(support.__file__)))
        done=0
        if ck.exists():
            if not a.resume:
                raise FileExistsError(ck)
            state=torch.load(ck,weights_only=True)
            if state['contract']!=contract:
                raise ValueError('resume contract changed')
            net.load_state_dict(state['net']);opt.load_state_dict(state['opt']);done=state['step']
        for step in range(done+1,221):
            ix=torch.randint(len(y),(32,),generator=torch.Generator().manual_seed(a.seed*100000+step))
            logits=net(x[ix]).squeeze(-1).masked_fill(~m[ix],-1e9)
            opt.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(logits,y[ix]).backward();opt.step()
            if step%55==0:
                save(ck,dict(contract=contract,step=step,net=net.state_dict(),opt=opt.state_dict()))
        w=a.out/'weights.pt'
        save(w,net.state_dict())
        result=dict(**stats(net,tensors(dev,old['train']+old['validation'],a.k)),
                    contract=contract,train_cover=len(y),weights_sha256=digest(w))
    else:
        seen=old['train']+old['validation']+dev
        new=support.pages(a.fresh)['validation']
        ids={r['id'] for r in seen}
        if len(new)!=400 or len({r['id'] for r in new})!=400 or any(r['id'] in ids for r in new):
            raise ValueError('overlapping or missing evaluation IDs')
        rows={}
        for k in (8,16):
            block=tensors(new,seen,k)
            for seed in (37,83):
                root=a.state/f'v117-k{k}-s{seed}'
                rec=json.loads((root/'result.json').read_bytes())
                w=root/'weights.pt'
                if digest(w)!=rec['weights_sha256'] or rec['contract']['k']!=k or rec['contract']['seed']!=seed:
                    raise ValueError('wrong frozen weights')
                net=model().eval(); net.load_state_dict(torch.load(w,weights_only=True))
                rows[f'k{k}-s{seed}']=dict(**stats(net,block),weights_sha256=digest(w))
        result=dict(results=rows,mode=a.mode,raw_questions=len(new),
                    source=digest(a.fresh/'page-receipt.json'))
        if a.mode=='diagnose':
            result['oracle_headroom']=rows['k16-s37']['oracle']-rows['k8-s37']['oracle']
    atomic(a.out/'result.json',dict(result,cpu_seconds=time.process_time()-start))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('fit','replicate','diagnose'),required=True)
    for path in ('prior','dev','out','fresh','state'):
        p.add_argument('--'+path,type=Path,required=path in ('prior','dev','out'))
    p.add_argument('--k',type=int,choices=(8,16));p.add_argument('--seed',type=int,choices=(37,83))
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    p.add_argument('--resume',action='store_true')
    run(p.parse_args())

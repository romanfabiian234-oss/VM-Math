"""Matched nonlinear classifier comparing word bags with local direction-aware format clues."""
import argparse
from collections import Counter
from hashlib import sha256
import json,re,time
from pathlib import Path

import torch
from torch import nn
from experiment_queue import atomic,read
from learned_arithmetic_chain import save
from scale_format_pairs_v142 import rows
import scale_format_pairs_v142 as source

TOK=re.compile(r'[a-z]+|[0-9]+|[%?.;,]')
FEATURES=256
ANCH={'decimal','fraction','ratio','percent','percentage','hundred','one'}
def encode(text,arm):
    tokens=TOK.findall(text.casefold())
    x=torch.zeros(FEATURES)
    for t in set(tokens):
        x[int(sha256(t.encode()).hexdigest()[:6],16)%128]=1.
    if arm=='bag':return x
    for i,t in enumerate(tokens):
        if t not in ANCH:continue
        for dist in (-4,-3,-2,-1,1,2,3,4):
            if 0<=i+dist<len(tokens):
                u=t+'|'+str(dist)+'|'+tokens[i+dist]
                x[128+int(sha256(u.encode()).hexdigest()[:6],16)%128]+=1.
    return x.clamp(max=1)
def tensors(data,arm):
    return torch.stack([encode(q,arm) for q,_,_ in data]),torch.tensor([y for _,y,_ in data])
def net():
    return nn.Sequential(nn.Linear(FEATURES,16),nn.Tanh(),nn.Linear(16,2))
def fit(a):
    t=time.process_time()
    tr=rows('fit')
    x,y=tensors(tr,a.arm)
    torch.manual_seed(a.seed);m=net();opt=torch.optim.AdamW(m.parameters(),lr=.009)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    ck=a.out.parent/'resume.pt'
    contract=dict(seed=a.seed,arm=a.arm,steps=260,code=sha256(Path(__file__).read_bytes()).hexdigest(),
                  data=sha256(Path(source.__file__).read_bytes()).hexdigest())
    start=0
    if ck.exists():
        if not a.resume:raise FileExistsError(ck)
        p=torch.load(ck,weights_only=True)
        if p['contract']!=contract:raise ValueError('changed corpus or model')
        m.load_state_dict(p['net']);opt.load_state_dict(p['opt']);start=p['step']
    for i in range(start+1,261):
        ix=torch.randint(len(x),(28,),generator=torch.Generator().manual_seed(a.seed*10000+i))
        loss=nn.functional.cross_entropy(m(x[ix]),y[ix])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if i%65==0:save(ck,dict(contract=contract,net=m.state_dict(),opt=opt.state_dict(),step=i))
    w=a.out.parent/'weights.pt';save(w,m.state_dict())
    atomic(a.out,dict(contract=contract,fit=len(tr),parameters=sum(p.numel() for p in m.parameters()),
                      weights_sha256=sha256(w.read_bytes()).hexdigest(),cpu_seconds=time.process_time()-t))
def evaluate(a):
    p=rows('held');summary={}
    for arm in ('bag','local'):
        x,y=tensors(p,arm)
        for seed in (37,83):
            root=a.state/f'v142-format-{arm}-{seed}'; w=root/'weights.pt';rec=read(root/'result.json')
            if sha256(w.read_bytes()).hexdigest()!=rec['weights_sha256']:raise ValueError('bad weight seal')
            if rec['contract']['data']!=sha256(Path(source.__file__).read_bytes()).hexdigest():raise ValueError('changed held panel')
            m=net().eval();m.load_state_dict(torch.load(w,weights_only=True))
            with torch.inference_mode():z=m(x).argmax(1).eq(y)
            group=Counter()
            for k in range(0,len(p),2):
                name=p[k][2];group[name+'_total']+=1
                group[name+'_both']+=bool(z[k] and z[k+1])
            summary[f'{arm}-{seed}']=dict(right=int(z.sum()),both=int(z.reshape(-1,2).all(1).sum()),kinds=group)
    margin=min(summary[f'local-{s}']['both']-summary[f'bag-{s}']['both'] for s in (37,83))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=summary,minimum_margin=margin,rows=len(p),pairs=len(p)//2,
                      scope='authored held format families; not independent author, natural full-solver or release benchmark'))
def diagnose(a):
    d=read(a.state/'v143-format-held.json'); out={}
    for s in (37,83):
        b=d['results'][f'local-{s}']['kinds']
        out[str(s)]={'regular':b['contrast_both']/b['contrast_total'],
                     'distractor_rich':b['hard_both']/b['hard_total']}
    atomic(a.out,dict(fractions=out,scope='secondary diagnosis on same frozen held panel; no tuning'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('out','state'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--mode',choices=('fit','eval','diag'),required=True);p.add_argument('--arm',choices=('bag','local'))
    p.add_argument('--seed',type=int,choices=(37,83));p.add_argument('--threads',type=int,choices=(1,),required=True)
    p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(a.threads)
    {'fit':fit,'eval':evaluate,'diag':diagnose}[a.mode](a)

"""Matched question-aware / table-only physical pointer fits from scratch."""
import argparse
from collections import Counter
from hashlib import blake2b,sha256
import json
from pathlib import Path
import re

import torch
from torch import nn
from torch.nn import functional as F
from experiment_queue import atomic,read
from tabmwp_subtraction_v184 import load

WORD=re.compile(r'[a-z]+|[0-9]+')
BUCKETS=1024; SLOTS=30; WIDTH=10; QUERY=40; STEPS=300
SEEDS=(307,509)
def terms(x):return WORD.findall(x.casefold())
def ids(x,n):
    return [1+int.from_bytes(blake2b(w.encode(),digest_size=4).digest(),'little')%(BUCKETS-1) for w in x[:n]]

def encode(rows):
    T=len(rows)
    q=torch.zeros(T,QUERY,dtype=torch.long); fields=torch.zeros(T,SLOTS,2,WIDTH,dtype=torch.long)
    coords=torch.zeros(T,SLOTS,3); present=torch.zeros(T,SLOTS,dtype=torch.bool)
    overlaps=torch.zeros(T,SLOTS,2); values=torch.zeros(T,SLOTS,dtype=torch.long)
    gold=[]; ans=[]
    for t,r in enumerate(rows):
        x=terms(r['question']); qw=ids(x,QUERY);q[t,:len(qw)]=torch.tensor(qw)
        qs=set(x)
        for k,(i,j,v,row,col) in enumerate(r['cells']):
            for n,s in enumerate((row,col)):
                words=terms(s); w=ids(words,WIDTH)
                fields[t,k,n,:len(w)]=torch.tensor(w)
                overlaps[t,k,n]=len(qs&set(words))/max(1,len(set(words)))
            values[t,k]=v;present[t,k]=True
            coords[t,k]=torch.tensor((i/10,j/10,torch.log1p(torch.tensor(float(v))).item()/10))
        gold.append(r['ij']);ans.append(r['answer'])
    return (q,fields,coords,present,overlaps),torch.tensor(gold),values,torch.tensor(ans)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.words=nn.Embedding(BUCKETS,16,padding_idx=0)
        self.rank=nn.Sequential(nn.Linear(16*5+5,48),nn.GELU(),nn.Linear(48,2))
    def bag(self,x):
        return self.words(x).sum(-2)/x.ne(0).sum(-1).clamp_min(1).unsqueeze(-1)
    def forward(self,q,fields,coords,present,overlaps):
        query=self.bag(q)[:,None,:].expand(-1,SLOTS,-1)
        l,r=self.bag(fields).unbind(2)
        z=torch.cat((query,l,r,query*l,query*r,coords,overlaps),-1)
        return self.rank(z).masked_fill(~present[:,:,None],-torch.inf)

def use_features(x,arm):
    q,f,c,n,o=x
    return x if arm=='question' else (torch.zeros_like(q),f,c,n,torch.zeros_like(o))
def h(p):return sha256(p.read_bytes()).hexdigest()
def save(path,obj):
    tmp=path.with_name(path.name+'.partial')
    torch.save(obj,tmp);tmp.replace(path)
def config(a,permit):
    return dict(arm=a.arm,seed=a.seed,steps=STEPS,train_seal=permit['train']['seal'],script=h(Path(__file__)))

def fit(a,p):
    rows,actual=load(a.source,False)
    if actual!=p['train']:raise ValueError('train scope mismatch')
    x,y,_,_=encode(rows);x=use_features(x,a.arm)
    torch.manual_seed(a.seed);g=torch.Generator().manual_seed(a.seed+2404)
    net=Net();opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.01)
    root=a.out.parent;root.mkdir(parents=True,exist_ok=True)
    ck=root/'resume.pt'; cfg=config(a,p); start=0
    if ck.exists():
        v=torch.load(ck,weights_only=True)
        if v['cfg']!=cfg:raise ValueError('invalid checkpoint contract')
        net.load_state_dict(v['net']);opt.load_state_dict(v['opt']);g.set_state(v['rng']);start=v['step']
    for step in range(start+1,STEPS+1):
        k=torch.randint(len(y),(40,),generator=g)
        z=net(*(t[k] for t in x))
        left=z[:,:,0]; right=z[:,:,1].masked_fill(F.one_hot(y[k,0],SLOTS).bool(),-torch.inf)
        loss=(F.cross_entropy(left,y[k,0])+F.cross_entropy(right,y[k,1]))/2
        opt.zero_grad();loss.backward();opt.step()
        if step%75==0:save(ck,dict(cfg=cfg,step=step,net=net.state_dict(),opt=opt.state_dict(),rng=g.get_state()))
    w=root/'weights.pt';save(w,net.state_dict())
    atomic(a.out,dict(cfg=cfg,rows=len(y),parameters=sum(t.numel() for t in net.parameters()),
                      checkpoint_sha=h(ck),weights_sha=h(w)))

def score(z,y,vals,ans):
    left=z[:,:,0].argmax(1)
    right=z[:,:,1].masked_fill(F.one_hot(left,SLOTS).bool(),-torch.inf).argmax(1)
    exact=(left==y[:,0])&(right==y[:,1])
    idx=torch.arange(len(left));ans_ok=vals[idx,left]-vals[idx,right]==ans
    return dict(ordered_pair=int(exact.sum()),answer=int(ans_ok.sum()),answer_collisions=int((ans_ok&~exact).sum()),
                left=int((left==y[:,0]).sum()),right=int((right==y[:,1]).sum()),
                reversed_pair=int(((left==y[:,1])&(right==y[:,0])).sum()))

def evaluate(a,p):
    te,actual=load(a.source,True)
    if actual!=p['test']:raise ValueError('test scope mismatch')
    tr,actual_train=load(a.source,False)
    if actual_train!=p['train']:raise ValueError('train scope mismatch')
    tx,ty,tv,ta=encode(te); rx,ry,rv,ra=encode(tr)
    metrics={}; diag={}
    with torch.inference_mode():
        for arm in ('question','table'):
            for seed in SEEDS:
                root=a.out.parent/f'v185-subtract-{arm}-{seed}';w=root/'weights.pt'
                proof=read(root/'result.json')
                if h(w)!=proof['weights_sha'] or proof['cfg']['arm']!=arm or proof['cfg']['seed']!=seed:raise ValueError('frozen fit mismatch')
                net=Net().eval();net.load_state_dict(torch.load(w,weights_only=True))
                key=f'{arm}-{seed}'
                metrics[key]=score(net(*use_features(tx,arm)),ty,tv,ta)
                diag[key]=dict(train=score(net(*use_features(rx,arm)),ry,rv,ra))
                if arm=='question':
                    diag[key]['masked_test']=score(net(*use_features(tx,'table')),ty,tv,ta)
    gains={str(s):{k:metrics[f'question-{s}'][k]-metrics[f'table-{s}'][k] for k in ('ordered_pair','answer')} for s in SEEDS}
    atomic(a.out,dict(metrics=metrics,diagnostic=diag,gains=gains,train_rows=len(tr),test_rows=len(te),
                      advance=all(g['ordered_pair']>=12 and g['answer']>=10 for g in gains.values()),
                      scope='Subtraction fixed, deterministic execution. TEST excludes exact prior tables and digit-masked prior questions. In-fit and masked diagnostics do not count as independent transfer.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--admission',type=Path,required=True);p.add_argument('--mode',choices=('fit','eval'),required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--arm',choices=('question','table'));a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    receipt=read(a.admission)
    if not receipt['fit_eligible']:raise ValueError('not admitted')
    (fit if a.mode=='fit' else evaluate)(a,receipt)

"""Matched bracket-conditioned vs mask-only recurrent binder, with compositional data."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_adaptive_rational_input import load_stack
from audit_learned_rational_input import hash_doc
from learned_arithmetic_chain import save
from learned_infix_binding import lex_side
from scoped_infix_binder import ScopedBinder,annotate
from train_infix_binding import audit,sealed
from vm_math_affine_neural_expression import parser_for

N=1200
B=48
DEPTH=4


def id_wrap(term,n,r):
    """Data generation records selected unary edits; never used during inference."""
    sign=0
    for _ in range(n):
        mark=r.choice(("","-","+"))
        term=mark+"("+term+")"
        sign^=int(mark=="-")
    return term,sign


def pattern(r,whole,inside):
    c=r.choice(("x*a","a*x","ax"))
    a,s=id_wrap(c,r.randint(0,inside),r)
    b,t=id_wrap("b",r.randint(0,inside),r)
    flip=r.randrange(2);minus=r.randrange(2)
    if flip:expression=b+("-" if minus else "+")+a;s^=minus
    else:expression=a+("-" if minus else "+")+b;t^=minus
    whole,e=id_wrap(expression,whole,r);s^=e;t^=e
    if flip:return whole,(2+t,s)
    return whole,(s,2+t)


def render(q,num):
    text,role=q
    return text.translate(str.maketrans({"a":str(num[0]),"b":str(num[1])})),role


def generated(r,whole,inner,lo,hi):
    while True:
        q,l=render(pattern(r,whole,inner),r.sample(range(lo,hi),2))
        try:lex_side(q)
        except ValueError:continue
        return q,l


def held():
    r=Random(9221668722);out=[]
    for group in ("held_magnitudes","held_double_scope","held_triple_scope"):
        for i in range(112):
            levels=(r.randint(0,1),r.randint(0,1)) if group=="held_magnitudes" else (2,2) if group=="held_double_scope" else (3,3)
            (u,a),(v,b)=[generated(r,k,2,400,900) for k in levels]
            out.append((group,u,v,a,b))
    return out


def batch(seed,j):
    r=Random(21392712+seed*10**8+j*4513)
    xx=[];pp=[];yy=[]
    for _ in range(B):
        q,k=generated(r,r.randrange(2),2,1,31)
        x,p,n=lex_side(q)
        xx.append(x);pp.append(p);yy.append(k)
    return tuple(torch.tensor(np.asarray(v),dtype=torch.long) for v in (xx,pp,yy))


class Wrapped(nn.Module):
    def __init__(self,m,brackets,enabled):
        super().__init__()
        self.m=m
        self.brackets=brackets
        self.enabled=enabled

    def forward(self,t,p,d):
        scopes=annotate(t.numpy(),self.brackets) if self.enabled else t.ne(0).numpy().astype(np.int64)
        return self.m(t,p,d,torch.from_numpy(scopes))


def train(a,rows,keys,seal):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    nn_model=ScopedBinder();m=Wrapped(nn_model,parser_for({37:7,83:23}[a.seed])[1],a.arm=="learned_scope")
    o=torch.optim.AdamW(nn_model.parameters(),lr=.0018,weight_decay=.005)
    cfg=dict(version=1,steps=N,seed=a.seed,depth=DEPTH,batch=B,arm=a.arm,scope_seed={37:7,83:23}[a.seed],
             params=sum(v.numel() for v in m.parameters()),seal=seal,train_outer=1,train_inner=2,
             train_support=[1,30],scope_values="frozen learned bracket state, not signed context")
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";hist=[];start=0
    if a.resume:
        d=torch.load(cp,weights_only=True,map_location="cpu")
        if d["contract"]!=cfg or not 0<d["step"]<=N:raise ValueError("wrong checkpoint")
        nn_model.load_state_dict(d["model"]);o.load_state_dict(d["optimizer"]);hist=d["history"];start=d["step"]
    elif cp.exists():raise FileExistsError(cp)
    t=perf_counter();c=process_time()
    m.train()
    for j in range(start+1,N+1):
        q,ix,y=batch(a.seed,j);pred=m(q,ix,DEPTH)
        loss=F.cross_entropy(pred.flatten(0,1),y.flatten())
        o.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
        if j%240==0:
            hist.append(dict(step=j,loss=float(loss.detach()),joint=float(pred.argmax(2).eq(y).all(1).float().mean())))
            save(cp,dict(step=j,contract=cfg,history=hist,model=nn_model.state_dict(),optimizer=o.state_dict()))
            print(json.dumps(hist[-1]),flush=True)
    fit=perf_counter()-t
    st=load_stack(a.stack,a.seed);trial=audit(m.eval(),DEPTH,rows,keys,st)
    # Frozen lesion: feed constant-scope channels only. No fitting in either evaluation.
    m.enabled=False; lesion=audit(m,DEPTH,rows,keys,st) if a.arm=="learned_scope" else None
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in nn_model.state_dict().items()})
    tmp.replace(w)
    out=dict(config=cfg,history=hist,results=trial,lesion=lesion,fit_seconds=fit,wall_seconds=perf_counter()-t,
             cpu_seconds=process_time()-c,weights_sha256=sha256(w.read_bytes()).hexdigest())
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(out,indent=2)+"\n");tmp.replace(a.out/"result.json")
    print(json.dumps(out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--arm",choices=("constant_scope","learned_scope"))
    p.add_argument("--out",type=Path);p.add_argument("--threads",type=int,default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--seal",action="store_true")
    p.add_argument("--resume",action="store_true");a=p.parse_args()
    rows=held();s,k=sealed(rows)
    if a.seal:print(json.dumps(s,indent=2))
    elif any(x is None for x in (a.seed,a.out,a.arm)):p.error("--seed, --arm and --out required")
    else:train(a,rows,k,s)

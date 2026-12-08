"""Test whether a learned contextual cue mask improves subword use on distractors."""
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

from audit_adaptive_system_width import stack
from audit_learned_rational_input import hash_doc
from gated_statement_subword import ContextGatedBinder
from learned_arithmetic_chain import save
from learned_statement_bind import MAX,TOKEN
from statement_subword import encoding
from train_statement_bind import ENTITIES,HIDDEN
from train_statement_subword import FAMILIES,audit,notice
from train_discrete_linear_system import source
from fractions import Fraction

N=1100
B=48
EXTRA=("route","folio","inventory","along")
NOVEL={
 "sum":("aggregating","summaries","totalization","combinational"),
 "diff":("differing","excessive","surplusage","deviated"),
 "weight":("priced","charged","billable","costlier"),
 "refuse":("cataloged","labeled","registered","indexed"),
}


def example(g,names,flip,nums,w,r,extra=None):
    p,label,positions,coeff=notice(g,names,flip,nums,w,r)
    if extra:
        p=p[:-1]+f" ; the {extra} is noted on the sheet."
    return p,label,positions,coeff


def vocab():
    t=set()
    for k,roots in FAMILIES.items():
        for r in roots[:-1]:
            for w in r[:2]:
                for s in range(16):
                    q=example(k,("priva","privb"),0,(3,5,7),w,Random(s),EXTRA[s%4])[0]
                    t.update(x.lower() for x in TOKEN.findall(q) if x.strip() and not x.isdigit() and x not in ("priva","privb"))
    return {a:i for i,a in enumerate(("<pad>","<unk>","<x>","<y>","<n>")+tuple(sorted(t)))}


def batch(s,j,v):
    r=Random(7956910+s*10**9+j*33191);out=[]
    for i in range(B):
        name=tuple(r.sample(ENTITIES,2));flip=bool(r.randrange(2));k=("sum","diff","weight","refuse")[(i+j)%4]
        w=FAMILIES[k][r.randrange(4)][r.randrange(2)]
        nums=(r.randrange(2,19),r.randrange(2,19),r.randrange(3,201))
        e=r.choice(EXTRA) if (i+j)%3==0 else None
        q,label,rr,_=example(k,name,flip,nums,w,r,e)
        x,z,_,ps=encoding(q,name,v,"subword",drop=Random(r.randrange(2**31)))
        y=np.full(MAX,-100,np.int64)
        for i,k in zip(ps,rr):y[i]=k
        tokens=[a.lower() for a in TOKEN.findall(q) if not a.isspace()]
        a=np.zeros(MAX,np.float32)
        for i,p in enumerate(tokens):a[i]=int(p==w)
        out.append((x,z,label,y,a))
    return tuple(torch.tensor(np.asarray(d)) for d in zip(*out))


def held():
    out=[]
    for g in ("known","morphology","distractors","new_roots"):
        r=Random(336319224)
        for i in range(64):
            names=tuple(r.sample(HIDDEN,2));x,y=r.sample(range(5,16),2);aa,bb=r.sample(range(4,19),2)
            a=("weight",(aa,bb,aa*x+bb*y)) if i%2 else ("sum",(2,3,x+y))
            b=("refuse",(3,5,197)) if i%8==0 else ("diff",(2,3,abs(x-y)))
            def choose(k):
                j=r.randrange(4);z=r.randrange(2)
                return NOVEL[k][j] if g=="morphology" else FAMILIES[k][-1][2] if g=="new_roots" else FAMILIES[k][j][z]
            p,w=choose(a[0]),choose(b[0])
            # Both modes see the same independent unseen distractors,
            # including morphological-looking terms in a nonbinding clause.
            e=r.choice(("surplusage","tariffing","combining","cataloging")) if g=="distractors" else None
            A=example(a[0],names,False,a[1],p,r,e)
            B=example(b[0],names,x<y,b[1],w,r,e)
            target=source(tuple(Fraction(o) for o in A[-1]+B[-1])) if B[-1] is not None else None
            out.append((g,names,A,B,target))
    return out


class Adapted(nn.Module):
    def __init__(self,module,gated):
        super().__init__();self.m=module;self.gated=gated

    def forward(self,t,v):
        a,b,_=self.m(t,v,apply=self.gated)
        return a,b


def train(a,rows,seal):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    v=vocab();m=ContextGatedBinder(len(v));o=torch.optim.AdamW(m.parameters(),lr=.0015)
    gated=a.mode=="gated"
    cfg=dict(version=1,seed=a.seed,mode=a.mode,steps=N,params=sum(p.numel() for p in m.parameters()),vocab=v,seal=seal)
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";hist=[];old=0
    if a.resume:
        r=torch.load(cp,weights_only=True,map_location="cpu")
        if r["contract"]!=cfg or not 0<r["step"]<=N:raise ValueError("checkpoint")
        m.load_state_dict(r["model"]);o.load_state_dict(r["optimizer"]);old=r["step"];hist=r["history"]
    elif cp.exists():raise FileExistsError(cp)
    t=perf_counter();c=process_time()
    for j in range(old+1,N+1):
        x,z,y,p,h=batch(a.seed,j,v);q,rr,anchor=m(x,z,apply=gated)
        w=x.ne(0)
        aux=F.binary_cross_entropy_with_logits(anchor[w],h[w],pos_weight=torch.tensor(5.0))
        loss=F.cross_entropy(q,y)+F.cross_entropy(rr.flatten(0,1),p.flatten())+.18*aux
        o.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
        if j%220==0:
            hist.append(dict(step=j,loss=float(loss.detach()),cue_loss=float(aux.detach())))
            save(cp,dict(step=j,model=m.state_dict(),optimizer=o.state_dict(),history=hist,contract=cfg))
    fit=perf_counter()-t
    m.eval()
    r=dict(config=cfg,history=hist,fit_seconds=fit,results=audit(Adapted(m,gated).eval(),"subword",rows,stack(a.seed,a.stack),v),
           wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as fd:
        np.savez_compressed(fd,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:z.detach().numpy() for k,z in m.state_dict().items()})
    tmp.replace(w);r["weights_sha256"]=sha256(w.read_bytes()).hexdigest()
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(a.out/"result.json")
    print(json.dumps(r))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path);p.add_argument("--mode",choices=("gated","free"))
    p.add_argument("--resume",action="store_true");p.add_argument("--seal",action="store_true");a=p.parse_args();d=held()
    v=vocab();assert all(y not in v for z in NOVEL.values() for y in z)
    h=dict(n=len(d),content=hash_doc(d),vocab=hash_doc(v))
    if a.seal:print(json.dumps(h,indent=2))
    elif any(k is None for k in (a.seed,a.mode,a.out)):p.error("--seed, --mode and --out required")
    else:train(a,d,h)

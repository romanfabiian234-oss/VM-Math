"""Matched clause-compositional curriculum before the frozen learned system solver."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import numpy as np
import torch
from torch.nn import functional as F

from audit_adaptive_system_width import packed,stack
from audit_learned_rational_input import hash_doc
from discrete_linear_system import jvp
from learned_arithmetic_chain import save
from learned_statement_bind import (ConstraintBinder,tokenize,emit,SUM,XY,YX,WEIGHT,REFUSAL,MAX,TOKEN)
from train_discrete_linear_system import normalized,source
from train_statement_bind import ENTITIES,HIDDEN

N=1000
B=48
BANK={
 "sum":(("count {a} and {b} together","combine the counts of {a} and {b}","put the {a} with the {b}"),
        ("the total is {n}","that gives {n} in all","there are {n} altogether")),
 "diff":(("{a} has more than {b}","{b} has fewer than {a}","the number of {a} exceeds the number of {b}"),
         ("the difference is {n}","the margin is {n}","the gap is {n}")),
 "weight":(("{a} cost {x} each","the price of each {a} is {x}","pay {x} for each {a}"),
           ("{b} cost {y} each","the price of each {b} is {y}","pay {y} for each {b}"),
           ("the bill is {n}","the total price is {n}","the cost altogether is {n}")),
 "refuse":(("a sign shows {a} and {b}","a drawing shows {a} and {b}","a folder lists {a} and {b}"),
           ("the label is {n}","the page is {n}","look for tag {n}")),
}
GLOSSARY={
 "sum":(("pool the inventory of {a} and {b}",),("their tally equals {n}",)),
 "diff":(("{a} outnumber {b}",),("the excess comes to {n}",)),
 "weight":(("an individual {a} sells for {x}",),("an individual {b} sells for {y}",),
           ("the whole receipt reads {n}",)),
 "refuse":(("the poster depicts {a} alongside {b}",),("its catalogue code reads {n}",)),
}


def vocabulary():
    base=("<pad>","<unk>","<x>","<y>","<n>")
    s=set()
    for group in BANK.values():
        for choices in group:
            for q in choices:
                z=q.format(a="entityx",b="entityy",x=1,y=2,n=3)
                s.update(t.lower() for t in TOKEN.findall(z) if t.strip() and t not in ("entityx","entityy") and not t.isdigit())
    s.update((";","."))
    return {a:i for i,a in enumerate(base+tuple(sorted(s)))}


def compose(g,names,flip,vals,direction,r,*,reserve=False,unknown=False,distract=False):
    a,b=names[::-1] if flip else names
    u,v,n=vals
    lex=(GLOSSARY if unknown else BANK)[g]
    if unknown:at=[0]*len(lex)
    else:
        while True:
            at=[r.randrange(len(c)) for c in lex]
            if (sum(at)%3==0)==reserve:break
    text=[p[j].format(a=a,b=b,x=u,y=v,n=n) for p,j in zip(lex,at)]
    loc=list(range(len(lex)))
    if direction:r.shuffle(loc)
    core=" ; ".join(text[i] for i in loc)+"."
    if distract:
        core="for the record ; "+core if r.randrange(2) else core+" ; read the statement closely."
    if g=="sum":return core,SUM,(),(1,1,n)
    if g=="diff":return core,YX if flip else XY,(),((-1,1) if flip else (1,-1))+(n,)
    if g=="refuse":return core,REFUSAL,(),None
    k=tuple(1-i if flip and i<2 else i for i in loc)
    return core,WEIGHT,k,((v,u) if flip else (u,v))+(n,)


def batch(seed,j,permute,voc):
    r=Random(2244511+seed*10**7+j*128383);xs=[];ys=[];ps=[]
    for k in range(B):
        q=("sum","diff","weight","refuse")[(k+j)%4];names=tuple(r.sample(ENTITIES,2))
        # Permutation is derived from an independent per-item stream so names, literals,
        # selected atom variants and subsequent batches are bit-matched between arms.
        flip=bool(r.randrange(2));values=(r.randrange(2,24),r.randrange(2,24),r.randrange(1,210))
        per=r.randrange(2**30)
        raw,y,roles,_=compose(q,names,flip,values,permute,Random(per))
        a,_,at=tokenize(raw,names,voc);ms=np.full(MAX,-100,dtype=np.int64)
        for i,v in zip(at,roles):ms[i]=v
        xs.append(a);ys.append(y);ps.append(ms)
    return tuple(torch.tensor(np.asarray(x)) for x in (xs,ys,ps))


def held():
    r=Random(276760955);x=[]
    for g in ("known_fixed","new_composition","front_or_tail","unfamiliar_words"):
        for i in range(64):
            n=tuple(r.sample(HIDDEN,2));a,b=r.sample(range(4,26),2);u,v=r.sample(range(2,14),2)
            k1="sum" if i%2 else "weight"
            # Mixed orientation is centered on the named entities, not on the answer sign.
            flip=(a<b);k2="refuse" if i%8==0 else "diff"
            A=compose(k1,n,False,(u,v,a+b if k1=="sum" else a*u+b*v),g!="known_fixed",r,
                      reserve=g!="known_fixed",unknown=g=="unfamiliar_words",distract=g=="front_or_tail")
            B=compose(k2,n,flip,(1,1,abs(a-b) if k2=="diff" else 17),g!="known_fixed",r,
                      reserve=g!="known_fixed",unknown=g=="unfamiliar_words",distract=g=="front_or_tail")
            exact=source(tuple(map(Fraction,A[-1]+B[-1]))) if B[-1] is not None else None
            x.append((g,n,A,B,exact))
    return x


@torch.inference_mode()
def audit(m,items,ctx,voc):
    points=[];inputs=[];s={}
    for _,n,a,b,_ in items:
        for q in (a,b):
            x,nm,z=tokenize(q[0],n,voc);inputs.append(x);points.append((nm,z))
    guess=[]
    for i in range(0,len(inputs),32):
        q,p=m(torch.tensor(np.asarray(inputs[i:i+32])),"relative")
        guess.extend(zip(q.argmax(1).tolist(),p.argmax(2).tolist()))
    for i,(g,n,a,b,k) in enumerate(items):
        stat=s.setdefault(g,Counter(n=0,exact=0,answers=0,statement_exact=0,false_accept=0))
        stat["n"]+=1;rows=[]
        for j,t in enumerate((a,b)):
            ix=2*i+j;y,z=guess[ix];v,p=points[ix];w=emit(y,z,p,v);rows.append(w)
            stat["statement_exact"]+=int(w==t[-1])
        if all(r is not None for r in rows):
            got=normalized(jvp(*packed(tuple(Fraction(p) for r in rows for p in r)),*ctx))
            if k is not None:
                stat["answers"]+=int(got[1]==k[1] and got[5]==k[5])
                stat["exact"]+=int(got==k and rows==[a[-1],b[-1]])
            else:stat["false_accept"]+=1
        elif k is None:
            stat["answers"]+=1;stat["exact"]+=int(rows==[a[-1],b[-1]])
    return s


def train(a,held,seal):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    v=vocabulary();m=ConstraintBinder(len(v));o=torch.optim.AdamW(m.parameters(),lr=.0017)
    cfg=dict(version=1,seed=a.seed,mode=a.mode,steps=N,params=sum(p.numel() for p in m.parameters()),
             vocabulary=v,train_seal=hash_doc(BANK),held=seal)
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";old=0;hist=[]
    if a.resume:
        d=torch.load(cp,weights_only=True,map_location="cpu")
        if d["contract"]!=cfg or not 0<d["step"]<=N:raise ValueError("checkpoint mismatch")
        m.load_state_dict(d["model"]);o.load_state_dict(d["optimizer"]);old=d["step"];hist=d["history"]
    elif cp.exists():raise FileExistsError(cp)
    start=perf_counter();c=process_time()
    for i in range(old+1,N+1):
        x,y,z=batch(a.seed,i,a.mode=="permuted",v)
        q,p=m(x,"relative");loss=F.cross_entropy(q,y)+F.cross_entropy(p.flatten(0,1),z.flatten())
        o.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
        if i%200==0:
            hist.append(dict(step=i,loss=float(loss.detach())))
            save(cp,dict(step=i,history=hist,contract=cfg,model=m.state_dict(),optimizer=o.state_dict()))
    r=dict(config=cfg,history=hist,results=audit(m.eval(),held,stack(a.seed,a.stack),v),
           wall_seconds=perf_counter()-start,cpu_seconds=process_time()-c)
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as fd:
        np.savez_compressed(fd,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:x.detach().numpy() for k,x in m.state_dict().items()})
    tmp.replace(w);r["weights_sha256"]=sha256(w.read_bytes()).hexdigest()
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(a.out/"result.json")
    print(json.dumps(r))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path);p.add_argument("--mode",choices=("fixed","permuted"))
    p.add_argument("--resume",action="store_true");p.add_argument("--seal",action="store_true");a=p.parse_args()
    rows=held();h=dict(n=len(rows),contents=hash_doc(rows))
    if a.seal:print(json.dumps(h,indent=2))
    elif any(x is None for x in (a.seed,a.mode,a.out)):p.error("--seed, --mode and --out required")
    else:train(a,rows,h)

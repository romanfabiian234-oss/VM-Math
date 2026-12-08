"""Matched ordered vs orderless neural compiler for elementary story constraints."""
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
from learned_statement_bind import ConstraintBinder,tokenize,emit,SUM,XY,YX,WEIGHT,REFUSAL,MAX,TOKEN
from train_discrete_linear_system import normalized,source

STEP=820
BATCH=48
# Assembled instructions emit only source quantity pointers; no prose goes to the exact solver.
TRAIN={
 "sum":[("{a} and {b} have {n} items altogether",()),("count {a} and {b} as a total of {n}",()),
        ("the total is {n} when {a} and {b} are counted",()),("{b} with {a} makes {n} items in all",())],
 "diff":[("{a} has {n} more items than {b}",()),("compared with {b} the number of {a} is {n} more",()),
         ("the number of {b} is {n} fewer than the number of {a}",()),("{b} has {n} fewer items than {a}",())],
 "weight":[("{a} cost {x} each and {b} cost {y} each for a total of {n}",(0,1,2)),
           ("the total is {n} at {y} per {b} and {x} per {a}",(2,1,0)),
           ("charge {x} for each {a} and {y} for each {b} with bill {n}",(0,1,2)),
           ("for {n} in all the price per {a} is {x} and per {b} is {y}",(2,0,1))],
 "refuse":[("{a} and {b} arrived at {n} without a quantity count",()),
           ("did {a} and {b} appear on day {n}",()),
           ("there is a photo of {a} with {b} labeled {n}",())],
}
HOLD={
 "sum":[("count {a} with {b} the number altogether is {n}",()),("{n} is the total of {b} and {a}",())],
 "diff":[("{n} more items belong to {a} than to {b}",()),("compared with {a} there are {n} fewer {b}",())],
 "weight":[("for {a} the charge is {x} each the total is {n} and {b} cost {y} each",(0,2,1)),
           ("the price is {y} per {b} and {x} per {a} and together they cost {n}",(1,0,2))],
 "refuse":[("the label was {n} and showed {b} and {a} without a count",()),
           ("on day {n} there was a photo of {b} and {a}",())],
}
LEX={
 "sum":[("the aggregate of {a} plus {b} equals {n}",())],
 "diff":[("{a} exceeds {b} by {n} units",())],
 "weight":[("spend {n} overall if each {b} is priced {y} and each {a} is priced {x}",(2,1,0))],
 "refuse":[("the poster about {a} and {b} displays code {n}",())],
}
ENTITIES=("stamps","coins","tulips","beads","cakes","ribbons","tickets","shells","bolts","nuts","apples","pears")
HIDDEN=("notebooks","pens","marbles","cards","origami","stickers","screws","washers","bottles","cups","plates","bowls")


def literal_style(mode,pool,names,flip,v,m,r):
    form,roles=pool[mode][r.randrange(len(pool[mode]))]
    a,b=names[::-1] if flip else names
    x,y=m
    text=form.format(a=a,b=b,n=v,x=x,y=y)
    if mode=="sum":k=SUM;eq=(1,1,v)
    elif mode=="diff":k=YX if flip else XY;eq=((-1,1) if flip else (1,-1))+(v,)
    elif mode=="weight":
        k=WEIGHT;eq=((y,x) if flip else (x,y))+(v,)
        if flip:roles=tuple(1-q if q<2 else q for q in roles)
    else:k=REFUSAL;eq=None
    return (text,k,roles,eq)


def vocab():
    words=("<pad>","<unk>","<x>","<y>","<n>")
    t=set()
    for g,entries in TRAIN.items():
        for q,_ in entries:
            t.update(s.lower() for s in TOKEN.findall(q.format(a="froba",b="frobb",x=1,y=2,n=3))
                     if s.strip() and not s.isdigit() and s not in ("froba","frobb"))
    v=words+tuple(sorted(t))
    return {w:i for i,w in enumerate(v)}


def training(seed,step):
    r=Random(99288169+seed*10**7+step*22139);pool=vocab()
    xx=[];yy=[];zz=[]
    for j in range(BATCH):
        names=tuple(r.sample(ENTITIES,2));mode=("sum","diff","weight","refuse")[(j+step)%4];flip=r.randrange(2)
        q,k,rs,_=literal_style(mode,TRAIN,names,flip,r.randrange(2,135),r.sample(range(1,18),2),r)
        x,_,at=tokenize(q,names,pool);z=np.full(MAX,-100,dtype=np.int64)
        for i,l in zip(at,rs):z[i]=l
        xx.append(x);yy.append(k);zz.append(z)
    return tuple(torch.tensor(np.asarray(k)) for k in (xx,yy,zz))


def held():
    r=Random(8102781451);out=[]
    for g,p in (("familiar",TRAIN),("unseen_layout",HOLD),("unseen_terms",LEX),("mixed",HOLD)):
        for i in range(56):
            names=tuple(r.sample(HIDDEN,2));x,y=r.sample(range(9,21),2)
            if i%3==0:a,b=r.sample(range(5,19),2);k1=('weight',False,a*x+b*y,(a,b))
            else:k1=("sum",i%2,x+y,(0,0))
            if i%7==0:k2=('refuse',i%2,123,(0,0))
            elif i%3==1:
                a,b=r.sample(range(5,18),2)
                k2=('weight',True,a*y+b*x,(a,b))
            else:k2=('diff',x<y,abs(x-y),(0,0))
            A=literal_style(k1[0],p,names,*k1[1:],r)
            B=literal_style(k2[0],TRAIN if g=="mixed" else p,names,*k2[1:],r)
            out.append((g,names,A,B))
    return out


def sealed(rows):
    g=[]
    for panel,names,a,b in rows:
        z=tuple(a[-1])+tuple(b[-1]) if a[-1] is not None and b[-1] is not None else None
        q=source(tuple(map(Fraction,z))) if z is not None else None
        g.append(q)
    return dict(n=len(rows),inputs=hash_doc(rows),keys=hash_doc(g)),g


@torch.inference_mode()
def audit(m,ordered,rows,keys,ctx):
    geom={};tok=[];part=[];v=vocab()
    for k,names,a,b in rows:
        for q in (a,b):
            x,num,at=tokenize(q[0],names,v);tok.append(x);part.append((num,at))
    dec=[]
    for k in range(0,len(tok),32):
        t,p=m(torch.tensor(np.asarray(tok[k:k+32])),ordered)
        dec.extend(zip(t.argmax(1).tolist(),p.argmax(2).tolist()))
    for i,((g,_,a,b),ref) in enumerate(zip(rows,keys)):
        ep=[];stat=geom.setdefault(g,Counter())
        for j,q in enumerate((a,b)):
            ix=i*2+j;mode,p=dec[ix];nu,at=part[ix];row=emit(mode,p,at,nu)
            ep.append(row);stat["statements"]+=1;stat["statements_exact"]+=int(row==q[-1])
            if q[-1] is None:stat["refuses"]+=1;stat["refuses_exact"]+=int(row is None)
        stat["systems"]+=1
        if all(v is not None for v in ep):
            t=normalized(jvp(*packed(tuple(Fraction(z) for row in ep for z in row)),*ctx))
            if ref is not None:
                stat["correct_endpoint"]+=int(t[1]==ref[1] and t[5]==ref[5])
                stat["full_exact"]+=int(ep==[a[-1],b[-1]] and t==ref)
            else:stat["false_accept"]+=1
        elif ref is None:
            stat["correct_endpoint"]+=1;stat["full_exact"]+=int(ep==[a[-1],b[-1]])
    return geom


def train(a,rows,keys,h):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    v=vocab();m=ConstraintBinder(len(v));o=torch.optim.AdamW(m.parameters(),lr=.002)
    ordered=a.mode
    cfg=dict(version=1,seed=a.seed,mode=a.mode,steps=STEP,params=sum(p.numel() for p in m.parameters()),
             vocabulary=v,train_seal=hash_doc([TRAIN,BATCH]),held=h)
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";hist=[];old=0
    if a.resume:
        b=torch.load(cp,weights_only=True,map_location="cpu")
        if b["contract"]!=cfg or not 0<b["step"]<=STEP:raise ValueError("checkpoint mismatch")
        m.load_state_dict(b["model"]);o.load_state_dict(b["optimizer"]);old=b["step"];hist=b["history"]
    elif cp.exists():raise FileExistsError(cp)
    t=perf_counter();c=process_time()
    for j in range(old+1,STEP+1):
        x,y,z=training(a.seed,j);q,p=m(x,ordered)
        loss=F.cross_entropy(q,y)+F.cross_entropy(p.flatten(0,1),z.flatten())
        o.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
        if j%164==0:
            hist.append(dict(step=j,loss=float(loss.detach()),relation_accuracy=float(q.argmax(1).eq(y).float().mean())))
            save(cp,dict(step=j,contract=cfg,model=m.state_dict(),optimizer=o.state_dict(),history=hist))
    out=dict(config=cfg,history=hist,results=audit(m.eval(),ordered,rows,keys,stack(a.seed,a.stack)),
             wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:x.detach().numpy() for k,x in m.state_dict().items()})
    tmp.replace(w);out["weights_sha256"]=sha256(w.read_bytes()).hexdigest()
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(out,indent=2)+"\n");tmp.replace(a.out/"result.json")
    print(json.dumps(out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--mode",choices=("ordered","relative","bag"));p.add_argument("--out",type=Path)
    p.add_argument("--resume",action="store_true");p.add_argument("--seal",action="store_true");a=p.parse_args()
    rows=held();h,keys=sealed(rows)
    if a.seal:print(json.dumps(h,indent=2))
    elif any(k is None for k in (a.seed,a.mode,a.out)):p.error("--seed, --mode and --out required")
    else:train(a,rows,keys,h)

"""Matched span tags vs role pointers for increasingly natural synthetic value problems."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from time import perf_counter,process_time

import numpy as np
import torch
from torch.nn import functional as F

from audit_adaptive_system_width import stack
from audit_learned_rational_input import hash_doc
from fused_learned_system import fused_minors
from learned_arithmetic_chain import save
from train_discrete_linear_system import normalized,source
from train_signed_register_route import arrays
from value_word_binder import MAX,SPECIAL,ValueBinder,encode,pointer_mask,recover

STEPS=1180
BATCH=32
TRAIN_NAMES=("orchid cards","river passes","blue bags","coral tags","tenant badges","metal clips","window tickets","youth entry","silk labels","oak trays","festival seats","supply books")
HOLD_NAMES=("gold tokens","plant vouchers","morning tickets","teacher passes","night badges","vendor slots","porch kits","rubber seals","native flowers","foam trays")
TRAIN=(
 ("they sold {C} items in all.","the number sold altogether was {C}.","a total of {C} were sold.","the whole order contained {C} items."),
 ("each {A} cost {P}.","the unit price for {A} was {P}.","they charged {P} per {A}.","{A} sold for {P} each."),
 ("each {B} cost {Q}.","the unit price for {B} was {Q}.","they charged {Q} per {B}.","{B} sold for {Q} each."),
 ("the total receipts were {T}.","they collected {T} altogether.","the final bill was {T}.","the combined value was {T}."),
)
REPHRASE=(
 ("there were {C} in the combined order.","the items in the entire sale numbered {C}."),
 ("for one {A} the customer paid {P}.","the charge, for any one {A}, came to {P}."),
 ("for one {B} the customer paid {Q}.","the charge, for any one {B}, came to {Q}."),
 ("the final price for all items came to {T}.","this brought in a combined {T}."),
)
NEW_WORDS=(
 ("the inventory tally was {C}.","checkout recorded {C} articles."),
 ("a {A} was priced at exactly {P}.","the tariff for a {A} was {P}."),
 ("a {B} was priced at exactly {Q}.","the tariff for a {B} was {Q}."),
 ("the transaction yielded {T} in revenue.","the merchant's takings came to {T}."),
)
CONTEXT=("the event featured {A} and {B}.", "a clerk recorded a sale involving {A} and {B}.",
         "the inventory had two categories, {A} and {B}.", "this sale concerned {A} and {B}.")
QUERY=("how many of each category were sold?", "find the number sold of each type.",
       "how many {A} and how many {B} were there?")
DISTRACTOR=(
 "a previous draft listed {U} items, but that was not used.",
 "a separate shop charged {V} last night.",
 "the clerk started at {U} in the morning.",
 "a proposed estimate of {V} was crossed out.",
 "someone brought {U} extra boxes.",
 "a sign listed a parking fee of {V}.",
)
FIELDS=re.compile(r"\{([A-Z]+)\}")
LABELS={"C":0,"P":1,"Q":2,"T":3}


def money(v,k):
    if k==0:return f"${v//100:,}.{v%100:02d}"
    if k==1:return f"{v} cents"
    if k==2:return f"{v//100}.{v%100:02d} dollars"
    return f"${v//100}.{v%100:02d}"


def make(r,names,bank,*,negative=False,distractors=0,new_money=False,repeat=False):
    x,y=r.sample(range(9,260),2)
    p,q=r.sample(range(45,925),2);t=p*x+q*y;c=x+y
    claims=dict(C=c,P=p,Q=q,T=t)
    args=dict(A=names[0],B=names[1],C=f"{c:,}" if c>=1000 else str(c),U=str(c if repeat else r.randrange(2,60)))
    for n in ("P","Q","T"):
        style=r.randrange(4) if new_money else r.randrange(2)
        args[n]=money(claims[n],style)
    v=p if repeat else r.randrange(50,1200)
    args["V"]=money(v,r.randrange(4) if new_money else r.randrange(2))
    blocks=[r.choice(q) for q in bank]
    if negative:
        i=r.randrange(4);blocks.pop(i)
    choices=DISTRACTOR if not new_money else DISTRACTOR+(
         "an archived quotation marked {V} applied to a different order.",
         "a delivery manifest listed {U} cartons, unrelated to this sale.")
    blocks.extend(r.sample(choices,distractors))
    r.shuffle(blocks)
    raw=" ".join([r.choice(CONTEXT),*blocks,r.choice(QUERY)])
    out=[];spans={};j=0;offset=0
    for hit in FIELDS.finditer(raw):
        part=raw[j:hit.start()];out.append(part);offset+=len(part)
        mark=hit[1];s=args[mark];out.append(s)
        if mark in LABELS:spans[LABELS[mark]]=(offset,offset+len(s))
        offset+=len(s);j=hit.end()
    out.append(raw[j:])
    return "".join(out),names,spans,(c,p,q,t) if not negative else None


def vocabulary():
    p=set()
    for i in range(128):
        raw,names,*_=make(Random(81831+i),TRAIN_NAMES[:2],TRAIN,negative=i%5==0,distractors=i%4)
        p.update(w.group().lower() for w in __import__("value_word_binder").scanner(names).finditer(raw)
                 if w.lastgroup in ("word","punc"))
    terms=SPECIAL+tuple(sorted(p))
    return {w:i for i,w in enumerate(terms)}


def encode_training(item,v):
    text,names,spans,gold=item
    t,u,val,end=encode(text,names,v)
    y=np.full(MAX,-100,np.int64);p=np.full(4,-100,np.int64)
    for i,s in end.items():y[i]=4
    for k,q in spans.items():
        hits=[i for i,v in end.items() if tuple(v)==tuple(q)]
        if len(hits)!=1:raise ValueError("training span tokenization mismatch")
        y[hits[0]]=k
        if gold is not None:p[k]=hits[0]
    return t,u,y,p,int(gold is not None)


def batch(seed,step,v):
    r=Random(25292981+seed*10**8+step*1703);z=[]
    for i in range(BATCH):
        names=tuple(r.sample(TRAIN_NAMES,2))
        z.append(encode_training(make(r,names,TRAIN,negative=(i+step)%5==0,distractors=r.randrange(4),
                                      repeat=(i+step)%4==0),v))
    return tuple(torch.tensor(np.asarray(q),dtype=torch.long) for q in zip(*z))


def held():
    r=Random(1166331983);z=[]
    for g in ("familiar","paraphrase","novel_terms","decoys","missing_fact"):
        for j in range(56):
            names=tuple(r.sample(HOLD_NAMES,2))
            code=TRAIN if g in ("familiar","decoys","missing_fact") else REPHRASE if g=="paraphrase" else NEW_WORDS
            d=3 if g in ("decoys","missing_fact") else r.randrange(2)
            x=make(r,names,code,negative=(g=="missing_fact"),distractors=d,
                   new_money=g!="familiar",repeat=g in ("decoys","missing_fact"))
            z.append((g,x))
    return z


def expected(vals):
    if vals is None:return None
    c,a,b,t=vals
    return source(tuple(map(Fraction,(1,1,c,a,b,t))),24,fused=True)


def numeric(vals,b,ar,cl,pv):
    c,a,e,t=vals
    q=tuple((0,v,1) for v in (1,1,c,a,e,t))
    ss,n,d,_=arrays(24,[(q,())])
    return normalized(fused_minors(ss[0],n[0],d[0],b,ar,cl,pv))


@torch.inference_mode()
def predict_one(m,text,names,v,mode):
    x,u,vals,end=encode(text,names,v)
    p,g=m(torch.tensor(x[None]))
    return recover(p[0],g[0],torch.tensor(u),vals,mode)


@torch.inference_mode()
def evals(m,data,keys,v,mode,p):
    x=[];meta=[]
    for group,(q,n,s,w) in data:
        z,u,vals,end=encode(q,n,v);x.append(z);meta.append((u,vals,end))
    decisions=[]
    for i in range(0,len(x),24):
        role,valid=m(torch.tensor(np.asarray(x[i:i+24])))
        for j,(a,b) in enumerate(zip(role,valid)):
            u,values,end=meta[i+j]
            decisions.append(recover(a,b,torch.tensor(u),values,mode))
    st={}
    for i,((g,(q,names,spans,gold)),exp) in enumerate(zip(data,keys)):
        pred=decisions[i]
        x=st.setdefault(g,Counter(n=0,values_exact=0,spans_exact=0,full_exact=0,false_accept=0,refuses=0))
        x["n"]+=1
        if pred is None:
            x["refuses"]+=1
            x["full_exact"]+=int(gold is None)
            continue
        if gold is None:x["false_accept"]+=1;continue
        d,slots=pred;end=meta[i][2]
        ev=(d==gold);span=tuple(end[k] for k in slots)==tuple(spans[j] for j in range(4))
        x["values_exact"]+=int(ev);x["spans_exact"]+=int(span)
        x["full_exact"]+=int(ev and span and numeric(d,*p)==exp)
    return st


def train(a,rows,keys,seal):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    v=vocabulary();m=ValueBinder(len(v));o=torch.optim.AdamW(m.parameters(),lr=.002)
    cfg=dict(version=1,seed=a.seed,mode=a.mode,steps=STEPS,params=sum(p.numel() for p in m.parameters()),vocab=v,
             training_seal=hash_doc((TRAIN,CONTEXT,QUERY,DISTRACTOR)),held=seal)
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";hist=[];old=0
    if a.resume:
        d=torch.load(cp,weights_only=True,map_location="cpu")
        if d["contract"]!=cfg or not 0<d["step"]<=STEPS:raise ValueError("training resume")
        m.load_state_dict(d["model"]);o.load_state_dict(d["optimizer"]);hist=d["history"];old=d["step"]
    elif cp.exists():raise FileExistsError(cp)
    t=perf_counter();c=process_time()
    for i in range(old+1,STEPS+1):
        z,u,lab,pick,valid=batch(a.seed,i,v);p,g=m(z)
        if a.mode=="tag":
            primary=F.cross_entropy(p.flatten(0,1),lab.flatten())
        else:
            active=valid.eq(1);p0=p[active,:,:4].transpose(1,2)
            mask=pointer_mask(u[active])
            primary=F.cross_entropy(p0.masked_fill(~mask,-1e4).reshape(-1,MAX),pick[active].flatten())
        loss=primary+F.cross_entropy(g,valid)
        o.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
        if (i%236)==0:
            hist.append(dict(step=i,loss=float(loss.detach())))
            save(cp,dict(step=i,history=hist,contract=cfg,optimizer=o.state_dict(),model=m.state_dict()))
            print(json.dumps(hist[-1]),flush=True)
    fio=perf_counter()-t
    r=dict(config=cfg,history=hist,fit_seconds=fio,results=evals(m.eval(),rows,keys,v,a.mode,stack(a.seed,a.stack)),
           wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:v.detach().numpy() for k,v in m.state_dict().items()})
    tmp.replace(w);r["weights_sha256"]=sha256(w.read_bytes()).hexdigest()
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(a.out/"result.json")
    print(json.dumps(r))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path);p.add_argument("--mode",choices=("tag","pointer"))
    p.add_argument("--resume",action="store_true");p.add_argument("--seal",action="store_true");a=p.parse_args()
    rows=held()
    ref=[expected(q[-1]) for _,q in rows]
    h=dict(n=len(rows),inputs=hash_doc(rows),reference=hash_doc(ref),vocab=hash_doc(vocabulary()))
    if a.seal:
        for _,q in rows:encode_training(q,vocabulary())
        print(json.dumps(h,indent=2))
    elif any(k is None for k in (a.seed,a.mode,a.out)):p.error("--seed, --mode and --out required")
    else:train(a,rows,ref,h)

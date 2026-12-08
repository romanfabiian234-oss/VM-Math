"""Matched broad clause-family curriculum with a frozen per-role null architecture."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import numpy as np
import torch
from torch.nn import functional as F

from audit_adaptive_system_width import stack
from audit_learned_rational_input import hash_doc
from learned_arithmetic_chain import save
from null_value_pointer import NullPointer
from train_null_value_pointer import audit
from train_value_word_binder import (TRAIN,HOLD_NAMES,TRAIN_NAMES,REPHRASE,NEW_WORDS,
                                     make,encode_training,expected,vocabulary)
from value_word_binder import MAX,pointer_mask,encode

B=32
N=1250
BROAD=(
 TRAIN[0]+("by closing the exact count was {C}.","the register records {C} units for those categories combined.",
          "across both categories there are {C}.","together they added up to {C} in number.",
          "the clerk marked {C} sold in the two groups.","the entire sale covered {C} pieces.",
          "the entry sheet says {C} sales in both groups.","they handed out {C} items in these categories altogether."),
 TRAIN[1]+("one {A} was priced at {P}.","for {A}, a customer paid {P} per unit.",
          "a customer paid {P} for every {A}.","the listed price, for a single {A}, came to {P}.",
          "the fee was {P} on each purchase of {A}.","a {A} carried a price of {P}.",
          "the charge on one {A} was {P}.","the seller took {P} each for {A}."),
 TRAIN[2]+("one {B} was priced at {Q}.","for {B}, a customer paid {Q} per unit.",
          "a customer paid {Q} for every {B}.","the listed price, for a single {B}, came to {Q}.",
          "the fee was {Q} on each purchase of {B}.","a {B} carried a price of {Q}.",
          "the charge on one {B} was {Q}.","the seller took {Q} each for {B}."),
 TRAIN[3]+("the receipt for the combined order shows {T}.","they took in {T} for those purchases.",
           "the drawer received {T} in all from this sale.","these purchases came to {T} altogether.",
           "the seller received {T} for just those items.","the sum paid by all customers was {T}.",
           "the subtotal for both categories amounted to {T}.","the merchant earned {T} in proceeds from these sales."),
)
NOVEL=(
 ("in the two listed groups the sale accounted for {C} in number.","the ledger counted {C} purchases across both varieties."),
 ("each purchase in the {A} category was charged at the single item rate of {P}.",
  "that customer paid {P} apiece for {A}."),
 ("each purchase in the {B} category was charged at the single item rate of {Q}.",
  "that customer paid {Q} apiece for {B}."),
 ("the final till reading for those transactions was {T}.","aggregate payment for only these objects was {T}."),
)
ALIAS=(
 ("the clerk handed out {C} pieces in all.",),
 ("buyers were charged {P} apiece for {A}.",),
 ("buyers were charged {Q} apiece for {B}.",),
 ("the receipts summed to {T} for both categories.",),
)


def voc():
    v=vocabulary()
    # Both experiments have identical input capacity even when a control
    # never observes some of the shared vocabulary in a binding role.
    xx=set()
    for clauses in BROAD:
        for phrase in clauses:
            xx.update(i for i in phrase.lower().replace(",","").replace(".","").split() if i.isalpha())
    for i in sorted(xx):
        if i not in v:v[i]=len(v)
    return v


def batch(seed,j,v,aug):
    z=[];p=BROAD if aug else TRAIN
    for i in range(B):
        r=Random(44011855+seed*10**9+j*4019+i*16711)
        n=tuple(r.sample(TRAIN_NAMES,2));missing=(j+i)%4==0
        hold=make(r,n,p,negative=missing,distractors=(j+i)%4,new_money=True,repeat=bool(i%2))
        x,u,tag,_,k=encode_training(hold,v)
        y=[]
        for ix in range(4):
            a=np.flatnonzero(tag==ix);y.append(int(a[0]) if len(a)==1 else MAX)
        z.append((x,u,np.asarray(y),k))
    return tuple(torch.tensor(np.asarray(x),dtype=torch.long) for x in zip(*z))


def held():
    zz=[]
    for g,bank in (("known",TRAIN),("new_layout",NOVEL),("short_paraphrase",REPHRASE),
                   ("alternate_phrasing",ALIAS),("absent",NOVEL)):
        r=Random(57614995)
        for i in range(56):
            names=tuple(r.sample(HOLD_NAMES,2));neg=g=="absent"
            x=make(r,names,bank,negative=neg,distractors=(i%4)+1,new_money=True,repeat=bool(i%2))
            zz.append((g,x,expected(x[-1])))
    return zz


def train(a,rows,h):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    v=voc();m=NullPointer(len(v));o=torch.optim.AdamW(m.parameters(),lr=.0017)
    cfg=dict(version=1,seed=a.seed,arm=a.arm,steps=N,params=sum(p.numel() for p in m.parameters()),
             vocab=v,held=h,transcript=hash_doc(BROAD))
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";old=0;history=[]
    if a.resume:
        d=torch.load(cp,weights_only=True,map_location="cpu")
        if d["contract"]!=cfg or not 0<d["step"]<=N:raise ValueError("checkpoint")
        m.load_state_dict(d["model"]);o.load_state_dict(d["optimizer"]);old=d["step"];history=d["history"]
    elif cp.exists():raise FileExistsError(cp)
    t=perf_counter();c=process_time()
    for i in range(old+1,N+1):
        x,u,y,k=batch(a.seed,i,v,a.arm=="diverse")
        p,q,n=m(x);z=p[:,:,:4].transpose(1,2).masked_fill(~pointer_mask(u),-1e4)
        z=torch.cat((z,n[:,:,None]),dim=2)
        loss=F.cross_entropy(z.reshape((-1,MAX+1)),y.flatten())+F.cross_entropy(q,k)+.13*F.binary_cross_entropy_with_logits(n,y.eq(MAX).float())
        o.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
        if i%250==0:
            history.append(dict(step=i,loss=float(loss.detach())))
            save(cp,dict(step=i,contract=cfg,model=m.state_dict(),optimizer=o.state_dict(),history=history))
            print(json.dumps(history[-1]),flush=True)
    fit=perf_counter()-t
    result=dict(config=cfg,history=history,results=audit(m.eval(),rows,stack(a.seed,a.stack),v,True),
                fit_seconds=fit,wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:x.detach().numpy() for k,x in m.state_dict().items()})
    tmp.replace(w);result["weights_sha256"]=sha256(w.read_bytes()).hexdigest()
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(result,indent=2)+"\n");tmp.replace(a.out/"result.json")
    print(json.dumps(result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path);p.add_argument("--arm",choices=("limited","diverse"))
    p.add_argument("--resume",action="store_true");p.add_argument("--seal",action="store_true");a=p.parse_args()
    rows=held();h=dict(n=len(rows),content=hash_doc(rows),vocab=hash_doc(voc()))
    if a.seal:
        for _,(q,aliases,_,_),_ in rows:encode(q,aliases,voc())
        print(json.dumps(h,indent=2))
    elif any(e is None for e in (a.seed,a.arm,a.out)):p.error("--seed --arm --out required")
    else:train(a,rows,h)

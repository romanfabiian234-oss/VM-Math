"""Matched per-role null training for missing-fact count/price problems."""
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
from null_value_pointer import NullPointer,predictions
from train_value_word_binder import (TRAIN,HOLD_NAMES,TRAIN_NAMES,REPHRASE,NEW_WORDS,make,encode_training,numeric,expected,
                                     vocabulary,pointer_mask)
from value_word_binder import encode,MAX

B=32
N=1280


def batch(seed,j,v):
    r=Random(669188217+seed*10**9+j*2451);out=[]
    for i in range(B):
        nm=tuple(r.sample(TRAIN_NAMES,2));neg=(i+j)%3==0
        episode=make(r,nm,TRAIN,negative=neg,distractors=r.randrange(2,5),new_money=True,repeat=bool(i%2))
        x,u,tag,ptr,k=encode_training(episode,v)
        per=[]
        for j0 in range(4):
            z=np.flatnonzero(tag==j0)
            per.append(int(z[0]) if len(z)==1 else MAX)
        out.append((x,u,ptr,np.asarray(per),k))
    return tuple(torch.tensor(np.asarray(p),dtype=torch.long) for p in zip(*out))


def held():
    r=Random(992018330);out=[]
    for g in ("known","paraphrased","distractor_overload","missing_hard","conflicting"):
        for i in range(64):
            names=tuple(r.sample(HOLD_NAMES,2))
            bank=TRAIN if g in ("known","distractor_overload") else REPHRASE if g in ("paraphrased","missing_hard") else NEW_WORDS
            text,n,spans,vals=make(r,names,bank,negative=g=="missing_hard",
                                  distractors=5 if g in ("distractor_overload","missing_hard") else r.randrange(3),
                                  new_money=True,repeat=g in ("distractor_overload","missing_hard"))
            if g=="conflicting":
                # State both incompatible current prices, not a prior draft or an estimate.
                text=f"Another current price for one {n[0]} is {vals[1]+37} cents; both prices are on the receipt. "+text
                vals=None;spans={}
            out.append((g,(text,n,spans,vals),expected(vals)))
    return out


@torch.inference_mode()
def audit(m,data,p,v,allow_null):
    x=[];labs=[];stats={}
    for _,(q,n,spans,vals),_ in data:
        q0,u,w,end=encode(q,n,v);x.append(q0);labs.append((u,w,end))
    hits=[]
    for i in range(0,len(x),24):
        z,valid,missing=m(torch.tensor(np.asarray(x[i:i+24])))
        for q,g,n,(u,w,e) in zip(z,valid,missing,labs[i:i+24]):
            hits.append(predictions(q,g,n,torch.tensor(u),w,allow_null))
    for i,((g,(_,_,spans,answers),ref),w) in enumerate(zip(data,hits)):
        d=stats.setdefault(g,Counter(n=0,exact=0,accepted=0,false_accept=0,spans_exact=0))
        d["n"]+=1
        if w is None:d["exact"]+=int(answers is None);continue
        d["accepted"]+=1
        if answers is None:d["false_accept"]+=1;continue
        z,ptr=w
        pos=labs[i][2]
        exact_span=tuple(pos[k] for k in ptr)==tuple(spans[j] for j in range(4))
        d["spans_exact"]+=int(exact_span)
        d["exact"]+=int(exact_span and z==answers and numeric(z,*p)==ref)
    return stats


def train(a,rows,seal):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    v=vocabulary();m=NullPointer(len(v));o=torch.optim.AdamW(m.parameters(),lr=.0017)
    flag=a.mode=="null"
    cfg=dict(version=1,seed=a.seed,steps=N,mode=a.mode,params=sum(p.numel() for p in m.parameters()),
             vocab=v,held=seal,train_contract="same partial messages; optional categorical null target")
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";hist=[];old=0
    if a.resume:
        f=torch.load(cp,weights_only=True,map_location="cpu")
        if f["contract"]!=cfg or not 0<f["step"]<=N:raise ValueError("checkpoint")
        m.load_state_dict(f["model"]);o.load_state_dict(f["optimizer"]);hist=f["history"];old=f["step"]
    elif cp.exists():raise FileExistsError(cp)
    t=perf_counter();c=process_time()
    for j in range(old+1,N+1):
        z,u,old_targets,all_targets,valid=batch(a.seed,j,v)
        p,g,n=m(z)
        auxiliary=F.binary_cross_entropy_with_logits(n,all_targets.eq(MAX).float())
        logits=p[:,:,:4].transpose(1,2).masked_fill(~pointer_mask(u),-1e4)
        if flag:
            q=torch.cat((logits,n[:,:,None]),dim=2)
            a_loss=F.cross_entropy(q.reshape(-1,MAX+1),all_targets.flatten())
        else:
            use=valid.eq(1);a_loss=F.cross_entropy(logits[use].reshape(-1,MAX),old_targets[use].flatten())
        loss=a_loss+F.cross_entropy(g,valid)+.13*auxiliary
        o.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
        if j%256==0:
            hist.append(dict(step=j,loss=float(loss.detach()),missing_loss=float(auxiliary.detach())))
            save(cp,dict(step=j,contract=cfg,optimizer=o.state_dict(),model=m.state_dict(),history=hist))
            print(json.dumps(hist[-1]),flush=True)
    fit=perf_counter()-t;m.eval();p=stack(a.seed,a.stack)
    r=dict(config=cfg,history=hist,fit_seconds=fit,results=audit(m,rows,p,v,flag),
           null_lesion=audit(m,rows,p,v,False) if flag else None,wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:v.detach().numpy() for k,v in m.state_dict().items()})
    tmp.replace(w);r["weights_sha256"]=sha256(w.read_bytes()).hexdigest()
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(a.out/"result.json")
    print(json.dumps(r))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--mode",choices=("control","null"))
    p.add_argument("--out",type=Path);p.add_argument("--seal",action="store_true");p.add_argument("--resume",action="store_true")
    a=p.parse_args();rows=held();h=dict(n=len(rows),contents=hash_doc(rows))
    if a.seal:
        v=vocabulary()
        for _,(q,n,_,_),_ in rows:encode(q,n,v)
        print(json.dumps(h,indent=2))
    elif any(x is None for x in (a.seed,a.out,a.mode)):p.error("--seed, --out, --mode required")
    else:train(a,rows,h)

"""Matched local-anchor position comparison with independent repeated-role traces."""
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

from adaptive_anchor_pointer import AnchorPointer
from audit_adaptive_system_width import stack
from audit_learned_rational_input import hash_doc
from learned_arithmetic_chain import save
from train_diverse_value_pointer import BROAD,NOVEL,voc
from train_null_value_pointer import audit
from train_value_word_binder import TRAIN_NAMES,HOLD_NAMES,expected,make,encode_training
from value_word_binder import MAX,pointer_mask,encode

B=32
N=1100


def augment(g,name,span,vals,which,v):
    a,b=name
    if which==0:extra=f"past notices about {a} and {b} were archived. "
    elif which==1:extra=f"an earlier draft for {b} stated 88 cents and {a} had a posted price of 95 cents, but that draft was not for this sale. "
    else:extra=f"the booth also advertised {b} with other items; the old sign was removed. "
    q=extra+g
    return q,name,{i:(u+len(extra),w+len(extra)) for i,(u,w) in span.items()},vals


def vocab():
    m=voc()
    x=("past","notices","archived","88","95","price","booth","advertised","removed","other","sign","earlier","posted","draft")
    for q in sorted(x):
        if q.isalpha() and q not in m:m[q]=len(m)
    return m


def fitdata(seed,j,v):
    r=Random(6291991+seed*10**9+j*8181);out=[]
    for i in range(B):
        n=tuple(r.sample(TRAIN_NAMES,2))
        q=make(r,n,BROAD,negative=(i+j)%4==0,distractors=i%3,new_money=True,repeat=bool(i%2))
        if i%2==0:q=augment(*q,which=r.randrange(3),v=v)
        x,u,tag,_,k=encode_training(q,v)
        ptr=[]
        for c in range(4):
            t=np.flatnonzero(tag==c);ptr.append(int(t[0]) if len(t)==1 else MAX)
        out.append((x,u,np.asarray(ptr),k))
    return tuple(torch.tensor(np.asarray(x),dtype=torch.long) for x in zip(*out))


def held():
    out=[]
    for g in ("compact","remote_mentions","nearby_old_price","novel_layout","missing_context"):
        r=Random(99134157)
        for i in range(48):
            n=tuple(r.sample(HOLD_NAMES,2));bank=BROAD if g in ("compact","remote_mentions","nearby_old_price") else NOVEL
            q=make(r,n,bank,negative=g=="missing_context",distractors=i%3,new_money=True,repeat=bool(i%2))
            if g!="compact":q=augment(*q,which=1 if g=="nearby_old_price" else rngcall(i),v=None)
            out.append((g,q,expected(q[-1])))
    return out


def rngcall(i):
    return 0 if i%2 else 2


class Decode(nn.Module):
    def __init__(self,module,mode):
        super().__init__();self.m=module;self.mode=mode
    def forward(self,x):
        return self.m(x,self.mode)


def train(a,rows,seal):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    v=vocab();m=AnchorPointer(len(v));o=torch.optim.AdamW(m.parameters(),lr=.00165)
    cfg=dict(version=1,seed=a.seed,mode=a.mode,params=sum(x.numel() for x in m.parameters()),
             steps=N,vocab=v,held=seal)
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";old=0;history=[]
    if a.resume:
        z=torch.load(cp,weights_only=True,map_location="cpu")
        if z["contract"]!=cfg or not 0<z["step"]<=N:raise ValueError("checkpoint")
        m.load_state_dict(z["model"]);o.load_state_dict(z["optimizer"]);old=z["step"];history=z["history"]
    elif cp.exists():raise FileExistsError(cp)
    t=perf_counter();c=process_time()
    for j in range(old+1,N+1):
        x,u,y,k=fitdata(a.seed,j,v);p,g,n=m(x,a.mode)
        row=p[:,:,:4].transpose(1,2).masked_fill(~pointer_mask(u),-1e4)
        row=torch.cat((row,n[:,:,None]),dim=2)
        loss=F.cross_entropy(row.reshape(-1,MAX+1),y.flatten())+F.cross_entropy(g,k)+.13*F.binary_cross_entropy_with_logits(n,y.eq(MAX).float())
        o.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);o.step()
        if j%220==0:
            history.append(dict(step=j,loss=float(loss.detach())))
            save(cp,dict(step=j,contract=cfg,model=m.state_dict(),optimizer=o.state_dict(),history=history))
            print(json.dumps(history[-1]),flush=True)
    s=perf_counter()-t
    r=dict(config=cfg,history=history,fit_seconds=s,results=audit(Decode(m.eval(),a.mode),rows,stack(a.seed,a.stack),v,True),
           wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:z.detach().numpy() for k,z in m.state_dict().items()})
    tmp.replace(w);r["weights_sha256"]=sha256(w.read_bytes()).hexdigest()
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(a.out/"result.json")
    print(json.dumps(r))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path);p.add_argument("--mode",choices=("first","nearest"))
    p.add_argument("--resume",action="store_true");p.add_argument("--seal",action="store_true");a=p.parse_args()
    d=held();h=dict(n=len(d),input_sha256=hash_doc(d),vocab_sha256=hash_doc(vocab()))
    if a.seal:
        v=vocab()
        for _,(q,n,_,_),_ in d:encode(q,n,v)
        print(json.dumps(h,indent=2))
    elif any(q is None for q in (a.seed,a.mode,a.out)):p.error("--seed, --mode, --out required")
    else:train(a,d,h)

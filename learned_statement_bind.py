"""Opt-in two-entity constraint binder; symbolic answers are not model inputs."""
import re

import numpy as np
import torch
from torch import nn

# Entities are passed as named anchors by the caller. Numeric identities stay positional.
TOKEN=re.compile(r"[A-Za-z]+|[0-9]+|[.,!?;]|\s+|\$",re.ASCII)
MAX=40
SUM,XY,YX,WEIGHT,REFUSAL=range(5)


def tokenize(text,names,vocab):
    if (not isinstance(text,str) or not text.isascii() or not 0<len(text)<=220
            or len(names)!=2 or names[0]==names[1] or not all(re.fullmatch("[a-z]+",n) for n in names)):
        raise ValueError("bounds")
    w=TOKEN.findall(text)
    if "".join(w)!=text:raise ValueError("unknown text symbol")
    w=[q.lower() for q in w if not q.isspace()]
    if len(w)>MAX:raise ValueError("token cap")
    ix=np.zeros(MAX,dtype=np.int64);numbers=[];at=[];seen=set()
    for k,t in enumerate(w):
        if t in names:
            seen.add(t);t=("<x>" if t==names[0] else "<y>")
        elif t.isdigit():
            if len(t)>4:raise ValueError("literal cap")
            numbers.append(int(t));at.append(k);t="<n>"
        ix[k]=vocab.get(t,1)
    if len(seen)!=2 or not 1<=len(numbers)<=3:raise ValueError("expected two named entities and up to three literals")
    return ix,numbers,at


class ConstraintBinder(nn.Module):
    def __init__(self,vocab_size,d=48):
        super().__init__()
        self.e=nn.Embedding(vocab_size,d,padding_idx=0)
        self.p=nn.Embedding(MAX,d)
        self.block=nn.TransformerEncoderLayer(d,4,d*2,0,batch_first=True,norm_first=False)
        self.kind=nn.Linear(d,5)
        self.role=nn.Linear(d,3)

    def forward(self,z,coordinates="ordered"):
        n=z.shape[1];valid=z.ne(0)
        h=self.e(z)
        pos=torch.arange(n,device=z.device)
        if coordinates=="ordered":
            h=h+self.p(pos)[None]
        elif coordinates=="relative":
            anchorx=z.eq(2).to(torch.int64).argmax(1)
            anchory=z.eq(3).to(torch.int64).argmax(1)
            def steps(anchor):
                return (pos[None]-anchor[:,None]+MAX//2).clamp(0,MAX-1)
            h=h+self.p(steps(anchorx))+.5*self.p(steps(anchory))
        elif coordinates!="bag":
            raise ValueError("unknown coordinates")
        h=self.block(h,src_key_padding_mask=~valid)
        summary=(h*valid[:,:,None]).sum(1)/valid.sum(1).clamp(min=1)[:,None]
        return self.kind(summary),self.role(h)


def emit(kind,p,positions,values):
    if kind==REFUSAL:return None
    if kind in (SUM,XY,YX):
        if len(values)!=1:return None
        return ((1,1),(1,-1),(-1,1))[kind]+(values[0],)
    if kind!=WEIGHT or len(values)!=3:return None
    k=[p[i] for i in positions]
    if len(set(k))!=3:return None
    a=[0]*3
    for j,x in zip(k,values):a[j]=x
    return tuple(a)

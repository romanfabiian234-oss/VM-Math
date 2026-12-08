"""Bounded neural verifier of four ordered physical evidence spans."""
import re

import numpy as np
import torch
from torch import nn

from value_word_binder import MAX,encode


def features(text,names,vocab):
    ids,kind,numbers,spans=encode(text,names,vocab,aliases=True)
    # Global question-channel flag, preserving original offsets and token order.
    # It is not a role label; an early interrogative is supported too.
    def interrogative(position):
        left=max(map(lambda k:text.rfind(k,0,position),".?!"))+1
        right=re.search(r"[.?!]",text[position:])
        return right is not None and right[0]=="?" and position>=left
    # Numeric and nonnumeric tokens share the exact tokenizer. Currency's
    # decimal point can be inside a token; no numeric tokens form query cues.
    from value_word_binder import scanner
    mask=[int(interrogative(m.start())) for m in scanner(tuple(names),True).finditer(text) if m.lastgroup!="space"]
    query=np.zeros(MAX,dtype=np.int64); query[:len(mask)]=mask
    return ids,query,kind,numbers,spans


def to_candidates(candidates,spans):
    inv={v:k for k,v in spans.items()}
    return np.asarray([[inv[u] for u in r] for r in candidates],dtype=np.int64).reshape(-1,4)


class Support(nn.Module):
    def __init__(self,size,dim=32):
        super().__init__()
        self.tokens=nn.Embedding(size,dim,padding_idx=0)
        self.mark=nn.Embedding(2,dim)
        self.ctx=nn.GRU(dim,dim//2,batch_first=True,bidirectional=True)
        self.read=nn.Linear(2*dim,dim)
        self.role=nn.Parameter(torch.randn(4,dim)*.1)
        self.single=nn.Linear(dim,1)
        self.joint=nn.Sequential(nn.Linear(4*dim,dim),nn.Tanh(),nn.Linear(dim,1))

    def forward(self,x,query,candidates):
        h,_=self.ctx(self.tokens(x)+self.mark(query))
        q=(h*query[:,:,None]).sum(1)/query.sum(1).clamp(min=1)[:,None]
        pos=candidates.clamp(min=0)
        z=h[torch.arange(len(h),device=h.device)[:,None,None],pos]
        qt=q[:,None,None,:].expand_as(z)
        a=torch.tanh(self.read(torch.cat((z,qt),-1))+self.role[None,None])
        unary=self.single(a).squeeze(-1).mean(-1)
        row=unary+self.joint(a.flatten(-2)).squeeze(-1)
        return row.masked_fill(candidates[...,0].lt(0),-1e4)

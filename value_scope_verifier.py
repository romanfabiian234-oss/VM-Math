"""Goal-to-narrative lexical alignment without claiming lexical match proves support."""
import re

import numpy as np
import torch
from torch import nn

from value_support_verifier import features
from value_word_binder import scanner

STOP=frozenset(("how many of the from in on for at and sold cost per each which "
                "did were was has have first second a an what is had to and sale "
                "report items units together this that those number amount are").split())
# Published intentionally generic stop list. Its membership never includes a
# generated role, event goal, receipt value, entity, or lexical case label.
BUCKETS=9


def scoped_features(text,names,vocab,mode):
    x,q,u,n,sp=features(text,names,vocab)
    tok=[m for m in scanner(tuple(names),True).finditer(text) if m.lastgroup!="space"]
    goal={m[0].lower() for i,m in enumerate(tok) if q[i] and m.lastgroup=="word"
          and len(m[0])>2 and m[0].lower() not in STOP}
    pivots=[i for i,m in enumerate(tok) if not q[i] and m.lastgroup=="word" and m[0].lower() in goal]
    for i,m in enumerate(tok):
        if q[i] or not pivots:continue
        b=[w for w in pivots if w<=i];a=[w for w in pivots if w>i]
        before=i-max(b) if b else 999
        after=min(a)-i if a else 999
        # Both directional horizons are encoded. Equality of an unseen
        # surface word remains visible even when its learned id is UNKNOWN.
        unsigned=lambda d: 0 if d<=5 else (1 if d<=20 else 2)
        if mode=="aligned":k=unsigned(before)*3+unsigned(after)
        elif mode=="erased":k=BUCKETS-1
        else:raise ValueError("unknown lexical view")
        x[i]+=len(vocab)*k
    return x,q,u,n,sp


class ScopeSupport(nn.Module):
    def __init__(self,size,dim=32):
        super().__init__();self.size=size
        self.tokens=nn.Embedding(size,dim,padding_idx=0)
        self.mark=nn.Embedding(2,dim)
        self.lex=nn.Embedding(BUCKETS,dim)
        self.ctx=nn.GRU(dim,dim//2,batch_first=True,bidirectional=True)
        self.read=nn.Linear(2*dim,dim)
        self.role=nn.Parameter(torch.randn(4,dim)*.1)
        self.single=nn.Linear(dim,1)
        self.joint=nn.Sequential(nn.Linear(4*dim,dim),nn.Tanh(),nn.Linear(dim,1))

    def forward(self,x,query,candidates):
        k=x//self.size;x=x%self.size
        h,_=self.ctx(self.tokens(x)+self.mark(query)+self.lex(k)*x.ne(0)[:,:,None])
        q=(h*query[:,:,None]).sum(1)/query.sum(1).clamp(min=1)[:,None]
        pos=candidates.clamp(min=0)
        z=h[torch.arange(len(h),device=h.device)[:,None,None],pos]
        qt=q[:,None,None,:].expand_as(z)
        a=torch.tanh(self.read(torch.cat((z,qt),-1))+self.role[None,None])
        row=self.single(a).squeeze(-1).mean(-1)+self.joint(a.flatten(-2)).squeeze(-1)
        return row.masked_fill(candidates[...,0].lt(0),-1e4)

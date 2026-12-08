"""Magnitude-independent neural binding of two affine terms per equation side."""
import re
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TOK=".#x+-*()"
RX=re.compile(r"[0-9]+|[x+*() -]",re.ASCII)
LENGTH=30


def lex_side(text):
    """Lex numbers without assigning signs, term roles, or precedence."""
    if not isinstance(text,str) or not text.isascii() or not 0<len(text)<=180:
        raise ValueError("bound")
    t=RX.findall(text)
    if "".join(t)!=text:raise ValueError("token")
    t=[q for q in t if q!=" "]
    if not 1<=len(t)<=LENGTH or t.count("x")!=1:raise ValueError("shape")
    a=np.zeros(LENGTH,dtype=np.int64);where=[];numbers=[]
    for i,q in enumerate(t):
        if q.isdigit():
            if len(q)>5 or int(q)>65535 or (q[0]=="0" and len(q)>1):raise ValueError("literal")
            where.append(i);numbers.append(int(q));q="#"
        a[i]=TOK.index(q)
    if len(where)!=2:raise ValueError("number_count")
    return a,np.asarray(where,dtype=np.int64),numbers


class Binder(nn.Module):
    def __init__(self,size=48):
        super().__init__()
        self.size=size
        self.emb=nn.Embedding(len(TOK),size,padding_idx=0)
        self.pos=nn.Embedding(LENGTH,size)
        self.qkv=nn.Linear(size,3*size)
        self.out=nn.Linear(size,size)
        self.hidden=nn.Sequential(nn.Linear(size,size*2),nn.GELU(),nn.Linear(size*2,size))
        self.norm1=nn.LayerNorm(size)
        self.norm2=nn.LayerNorm(size)
        self.head=nn.Linear(size,4)

    def forward(self,token,at,depth):
        b,n=token.shape
        pad=token.ne(0)[:,None,None,:]
        x=self.emb(token)+self.pos(torch.arange(n,device=token.device))[None]
        for _ in range(depth):
            q,k,v=self.qkv(x).reshape(b,n,3,4,self.size//4).permute(2,0,3,1,4)
            y=F.scaled_dot_product_attention(q,k,v,attn_mask=pad).transpose(1,2).reshape(b,n,self.size)
            x=self.norm1(x+self.out(y))
            x=self.norm2(x+self.hidden(x))
        return self.head(x[torch.arange(b,device=token.device)[:,None],at])

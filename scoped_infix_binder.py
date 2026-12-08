"""Shared recurrent binder with optional independently learned bracket features."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_infix_binding import Binder,LENGTH,TOK


def annotate(tokens,brackets):
    """Expose nesting estimates, not signs, parse trees, or math labels."""
    x=np.asarray(tokens)
    if x.ndim!=2 or x.shape[1]!=LENGTH:raise ValueError("token dimensions")
    a,*update=brackets
    out=np.zeros_like(x,dtype=np.int64)
    h=np.zeros(len(x),dtype=np.int64)
    for j in range(LENGTH):
        symbol=x[:,j];seen=symbol!=0
        k=np.where(symbol==TOK.index("("),0,np.where(symbol==TOK.index(")"),1,2))
        out[:,j]=np.where(seen,h+1,0)
        h=np.where(seen,np.rint(a*h+np.asarray(update)[k]).astype(np.int64),h)
        if (h<0).any() or (h>18).any():raise ValueError("input scope not valid")
    if (h!=0).any():raise ValueError("unclosed scope")
    return out


class ScopedBinder(Binder):
    def __init__(self,size=48):
        super().__init__(size)
        self.scope=nn.Embedding(20,size,padding_idx=0)

    def forward(self,token,at,depth,scopes):
        b,n=token.shape;pad=token.ne(0)[:,None,None,:]
        x=self.emb(token)+self.pos(torch.arange(n,device=token.device))[None]+self.scope(scopes)
        for _ in range(depth):
            q,k,v=self.qkv(x).reshape(b,n,3,4,self.size//4).permute(2,0,3,1,4)
            y=F.scaled_dot_product_attention(q,k,v,attn_mask=pad).transpose(1,2).reshape(b,n,self.size)
            x=self.norm1(x+self.out(y))
            x=self.norm2(x+self.hidden(x))
        return self.head(x[torch.arange(b,device=token.device)[:,None],at])

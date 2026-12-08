"""Same-capacity quantity adapters: own local clause vs all mention windows."""
from functools import lru_cache

import torch
from torch import nn

from learned_operation_triplets import OperationTriplets
from neural_local_quantity_span import neighbors


class QuantityContext(OperationTriplets):
    def __init__(self,vocab,route,d=96):
        if route not in ("local","global"): raise ValueError("unregistered context route")
        super().__init__(len(vocab),True,True,d=d)
        self.vocab=tuple(vocab)
        self.context_route=route
        self.span_project=nn.Sequential(nn.Linear(d,d),nn.LayerNorm(d))
        self.span_gain=nn.Parameter(torch.zeros(()))
        self.span_indices=lru_cache(maxsize=6000)(self._span_indices)

    def _span_indices(self,toks,loc):
        return neighbors([self.vocab[t] for t in toks],loc)

    def span_views(self,tok,positions,valid):
        # Gather at most 2*6 tokens per explicit quantity; padding is never averaged.
        b,n=positions.shape
        locs=torch.zeros((b,n,12),dtype=torch.long,device=tok.device)
        keys=torch.zeros_like(locs,dtype=torch.bool)
        for i,(seq,ps,ok) in enumerate(zip(tok.tolist(),positions.tolist(),valid.tolist(),strict=True)):
            lookup=self.span_indices(tuple(t for t in seq if t!=0),tuple(x for x,v in zip(ps,ok) if v))
            for slot,(p,m) in enumerate(zip(ps,ok)):
                if m:
                    group=lookup[p]
                    locs[i,slot,:len(group)]=torch.tensor(group,dtype=torch.long,device=tok.device)
                    keys[i,slot,:len(group)]=True
        tokens=tok[torch.arange(b,device=tok.device)[:,None,None],locs]
        span=(self.emb(tokens)*keys[...,None]).sum(2)/keys.sum(2)[...,None].clamp_min(1)
        support=keys.any(-1)
        if self.context_route=="global":
            span=((span*support[...,None]).sum(1,keepdim=True)/
                  support.sum(1,keepdim=True)[...,None].clamp_min(1)).expand(-1,n,-1)
        return span,support

    def planner_context(self,tok,positions,valid):
        _,pool,actual=self.encode(tok,positions,valid)
        span,support=self.span_views(tok,positions,valid)
        actual=actual+self.span_gain.tanh()*self.span_project(span)*support[...,None]
        return pool,actual,None

"""Contextual cue gate for learned subword representations, no cue labels at inference."""
import torch
from torch import nn

from statement_subword import LexicalBinder


class ContextGatedBinder(LexicalBinder):
    def __init__(self,vocab_size,d=48):
        super().__init__(vocab_size,d)
        self.cue=nn.Sequential(nn.Conv1d(d,d,5,padding=2),nn.GELU(),nn.Conv1d(d,1,1))

    def forward(self,z,code,apply=True):
        n=z.shape[1];valid=z.ne(0);pos=torch.arange(n,device=z.device)
        x=z.eq(2).long().argmax(1);y=z.eq(3).long().argmax(1)
        def dx(k):return (pos[None]-k[:,None]+n//2).clamp(0,n-1)
        base=self.e(z)+self.p(dx(x))+.5*self.p(dx(y))
        c=self.cue(base.transpose(1,2))[:,0]
        chars=self.gram(code)
        den=code.ne(0).sum(2).clamp(min=1).float().sqrt()[:,:,None]
        amount=(.15+.85*c.sigmoid())[:,:,None] if apply else 1.0
        h=self.block(base+amount*chars.sum(2)/den,src_key_padding_mask=~valid)
        summary=(h*valid[:,:,None]).sum(1)/valid.sum(1).clamp(min=1)[:,None]
        return self.kind(summary),self.role(h),c

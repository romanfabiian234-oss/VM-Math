"""A per-role learned abstention sentinel for partly specified value messages."""
import torch
from torch import nn

from value_word_binder import ValueBinder,pointer_mask


class NullPointer(ValueBinder):
    def __init__(self,v,d=48):
        super().__init__(v,d)
        # Can represent absence per semantic role, independent of lexically nearby distractors.
        self.no_fact=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,4))

    def forward(self,z):
        valid=z.ne(0);pos=torch.arange(z.shape[1],device=z.device)
        x=z.eq(2).long().argmax(1);y=z.eq(3).long().argmax(1)
        d=lambda k:(32+pos[None]-k[:,None]).clamp(0,64)
        q=self.e(z)+self.p(d(x))+.5*self.p(d(y))
        h,_=self.seq(q)
        pooled=(h*valid[:,:,None]).sum(1)/valid.sum(1).clamp(min=1)[:,None]
        return self.role(h),self.valid(pooled),self.no_fact(pooled)


def predictions(p,g,none,u,vals,allow_null):
    if int(g.argmax())!=1:return None
    masks=pointer_mask(u[None])[0]
    if not masks.any(1).all():return None
    logits=p[:,:4].T.masked_fill(~masks,float("-inf"))
    if allow_null:logits=torch.cat((logits,none[:,None]),dim=1)
    picks=logits.argmax(1).tolist()
    if len(set(picks))!=4 or not all(z in vals for z in picks):
        return None
    return tuple(vals[z] for z in picks),tuple(picks)

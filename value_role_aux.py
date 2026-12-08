"""A structured candidate verifier with separate learned role and row evidence."""
import torch
from torch import nn

from value_scope_verifier import ScopeSupport


class RoleAux(ScopeSupport):
    def __init__(self,size,dim=32):
        super().__init__(size,dim)
        self.entity_position=nn.Embedding(17,dim)
        self.role_location=nn.Sequential(nn.Linear(2*dim,dim),nn.Tanh(),nn.Linear(dim,4))

    def forward_with_roles(self,x,query,candidates):
        k=x//self.size;x=x%self.size
        t=torch.arange(x.shape[1],device=x.device)[None,:]
        def relative(key):
            a=x.eq(key)
            before=torch.where(a,t,-x.shape[1]).cummax(1).values
            after=torch.where(a,t,2*x.shape[1]).flip((1,)).cummin(1).values.flip((1,))
            nearest=torch.where(t-before<=after-t,before,after)
            return (t-nearest).clamp(-8,8)+8
        e=self.entity_position(relative(2))-.5*self.entity_position(relative(3))
        h,_=self.ctx(self.tokens(x)+self.mark(query)+(self.lex(k)+e)*x.ne(0)[:,:,None])
        q=(h*query[:,:,None]).sum(1)/query.sum(1).clamp(min=1)[:,None]
        ref=self.role_location(torch.cat((h,q[:,None,:].expand_as(h)),-1))
        pick=candidates.clamp(min=0)
        ix=torch.arange(len(x),device=x.device)[:,None,None]
        z=h[ix,pick];qt=q[:,None,None,:].expand_as(z)
        a=torch.tanh(self.read(torch.cat((z,qt),-1))+self.role[None,None])
        avg=self.single(a).squeeze(-1).mean(-1)
        joint=self.joint(a.flatten(-2)).squeeze(-1)
        prior=ref[ix,pick,torch.arange(4,device=x.device)[None,None,:]].mean(-1)
        return (avg+joint+.45*prior).masked_fill(candidates[...,0].lt(0),-1e4),ref

    def forward(self,x,query,candidates):
        return self.forward_with_roles(x,query,candidates)[0]


def role_auxiliary(logits,selection,positive,role_mask):
    """Learning four addresses from gold roles, not using oracle roles at inference."""
    supervised=logits[positive].transpose(1,2).masked_fill(~role_mask[positive],-1e4)
    y=selection[positive].reshape(-1)
    return torch.nn.functional.cross_entropy(supervised.reshape(-1,supervised.shape[-1]),y)

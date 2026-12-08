"""Compact shared-weight Transformer encoder for neural mathematical planning."""
import torch
from torch import nn
from torch.nn import functional as F

from train_constant_planner import ConstantFactor


class LatentBlock(nn.Module):
    def __init__(self,d=96,inner=64):
        super().__init__()
        self.a_norm=nn.LayerNorm(d)
        self.m_norm=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d,bias=False)
        self.out=nn.Linear(d,d,bias=False)
        self.mlp=nn.Sequential(nn.Linear(d,inner),nn.GELU(),nn.Linear(inner,d))

    def forward(self,x,shown):
        b,l,d=x.shape
        q,k,v=self.qkv(self.a_norm(x)).reshape(b,l,3,4,d//4).permute(2,0,3,1,4).unbind()
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=shown[:,None,None,:])
        x=x+.5*self.out(y.transpose(1,2).reshape(b,l,d))
        return x+.5*self.mlp(self.m_norm(x))


class AttentiveFactor(ConstantFactor):
    def __init__(self,v,enabled,passes,d=96):
        super().__init__(v,enabled,d)
        if passes not in (1,3):
            raise ValueError("expected preregistered attention depth")
        self.passes=passes
        del self.enc
        self.block=LatentBlock(d)
        self.norm=nn.LayerNorm(d)
        # No additional parameters or different initialization across pass counts.
        dim=torch.arange(0,d,2)
        freq=10000.0**(-dim/d)
        angles=torch.arange(256)[:,None]*freq[None,:]
        self.register_buffer("position",torch.stack((angles.sin(),angles.cos()),-1).flatten(1),persistent=False)

    def encode(self,tok,positions,valid):
        b=torch.arange(len(tok),device=tok.device)[:,None]
        flags=torch.zeros_like(tok)
        flags[b.expand_as(positions)[valid],positions[valid]]=1
        show=tok.ne(0)
        state=self.emb(tok)+flags[:,:,None]*self.anchor+.15*self.position[:tok.shape[1]]
        for _ in range(self.passes):
            state=self.block(state,show)
        state=self.norm(state)
        pool=(state*show[:,:,None]).sum(1)/show.sum(1,keepdim=True).clamp_min(1)
        return state,pool,state[b,positions]

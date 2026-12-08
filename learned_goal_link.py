"""A neural link from each quantity's local wording to question wording."""
import torch
from torch import nn
from torch.nn import functional as F

from train_constant_planner import ConstantFactor


class GoalLink(ConstantFactor):
    """Pairwise compatibility over token neighborhoods, no entity rules."""
    def __init__(self,vocab):
        super().__init__(len(vocab),True)
        self.dot=vocab.index(".")
        self.query=vocab.index("?")
        self.digits=tuple(i for i,w in enumerate(vocab) if len(w)==1 and w in "0123456789")
        self.local_score=nn.Linear(96,1,bias=False)
        self.local_key=nn.Linear(192,48,bias=False)
        self.query_key=nn.Linear(192,48,bias=False)
        self.link_scale=nn.Parameter(torch.tensor(0.0))

    def question(self,tok):
        visible=tok!=0
        columns=torch.arange(tok.shape[-1],device=tok.device)[None,:]
        query=(columns*(tok==self.query)).amax(-1,keepdim=True)
        digit=torch.isin(tok,tok.new_tensor(self.digits))
        decimal=F.pad(digit[:,:-1],(1,0)) & F.pad(digit[:,1:],(0,1))
        left=(columns*((tok==self.dot)&~decimal&(columns<query))).amax(-1,keepdim=True)
        segment=visible&(columns>left)&(columns<=query)
        return torch.where((query>left+1),segment,visible)

    def forward(self,tok,positions,valid,steps):
        states,res,actual=self.encode(tok,positions,valid)
        literal=self.emb(tok)
        offsets=torch.arange(-7,4,device=tok.device)
        neighborhood=positions[:,:,None]+offsets
        safe=neighborhood.clamp(0,tok.shape[1]-1)
        b=torch.arange(len(tok),device=tok.device)[:,None,None]
        local=literal[b,safe]
        available=(neighborhood==safe)&(tok[b,safe]!=0)
        priority=self.local_score(local).squeeze(-1).masked_fill(~available,-1e4).softmax(-1)
        local_summary=(priority[:,:,:,None]*local).sum(-2)
        qty=self.local_key(torch.cat((actual,local_summary),-1))
        query=self.query_key(torch.cat((states,literal),-1))
        sim=torch.einsum("bmd,btd->bmt",qty,query)/48**.5
        shown=self.question(tok)
        relevant=sim.masked_fill(~shown[:,None,:],-1e4).logsumexp(-1)
        relevant=relevant-shown.sum(-1,keepdim=True).clamp_min(1).log()
        bias=self.link_scale.tanh()*relevant
        return self.decode(res,actual,valid,steps,bias)

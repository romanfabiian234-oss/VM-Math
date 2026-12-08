"""A controlled twin-view encoder with identical parameters across scopes."""
import torch
from torch import nn
from torch.nn import functional as F

from learned_gsm_baseline import Q
from learned_operation_triplets import OperationTriplets
from train_factor_planner import encode_packed


class PairedContext(OperationTriplets):
    def __init__(self,vocab,mode,width=96):
        if mode not in ("whole","split"):
            raise ValueError("invalid context mode")
        super().__init__(len(vocab),True,True,d=width)
        self.mode=mode
        self.period=vocab.index(".")
        self.qmark=vocab.index("?")
        self.bang=vocab.index("!") if "!" in vocab else -1
        self.digits=tuple(i for i,x in enumerate(vocab) if len(x)==1 and x in "0123456789")
        self.goal_gate=nn.Linear(width*2,width)
        self.goal_key=nn.Linear(width,width)
        self.quantity_key=nn.Linear(width,width)
        self.quantity_mix=nn.Linear(width,width,bias=False)

    def views(self,tok,positions,valid):
        if self.mode=="whole":
            return tok,tok
        pos=torch.arange(tok.shape[1],device=tok.device)[None,:]
        original=tok.ne(0)
        last=(pos*original).amax(1,keepdim=True)
        end=(pos*tok.eq(self.qmark)).amax(1,keepdim=True)
        end=torch.where(end>0,end,last)
        d=torch.isin(tok,tok.new_tensor(self.digits))
        decimal=F.pad(d[:,:-1],(1,0))&F.pad(d[:,1:],(0,1))
        break_here=(tok.eq(self.period)&~decimal)|tok.eq(self.qmark)|tok.eq(self.bang)
        start=(pos*(break_here&(pos<end))).amax(1,keepdim=True)
        eligible=(start>0)&(end-start>=3)&~(valid&(positions>start)).any(1,keepdim=True)
        story=tok.masked_fill(pos>start,0)
        physical=(start+pos).clamp(0,tok.shape[1]-1)
        question=tok.gather(1,physical).masked_fill(pos>end-start,0)
        question[:,0]=Q
        return torch.where(eligible,story,tok),torch.where(eligible,question,tok)

    def planner_context(self,tok,positions,valid):
        story,query=self.views(tok,positions,valid)
        _,body,bank=self.encode(story,positions,valid)
        _,ask=encode_packed(self.enc,self.emb(query),query)
        gate=torch.sigmoid(self.goal_gate(torch.cat((body,ask),-1)))
        pool=body+gate*ask
        joint=torch.tanh(self.quantity_key(bank)+self.goal_key(ask)[:,None])
        actual=bank+self.quantity_mix(joint)
        return pool,actual,None

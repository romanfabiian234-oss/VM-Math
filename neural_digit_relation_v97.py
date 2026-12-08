"""Width-independent scratch decimal relation cell (MSD-first scan)."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

RELATIONS=(-1,0,1)
LESS,EQUAL,GREATER=range(len(RELATIONS))
DIGITS=10
DIGIT_WIDTH=12
HIDDEN=32


def _digits(x):
    return (isinstance(x,torch.Tensor)
            and x.dtype in (torch.int8,torch.uint8,torch.int16,torch.int32,torch.int64)
            and bool(((x>=0)&(x<DIGITS)).all()))


class Cell(nn.Module):
    """Learn every executable transition; equality only selects initial class."""
    def __init__(self):
        super().__init__()
        self.digit=nn.Embedding(DIGITS,DIGIT_WIDTH)
        self.update=nn.Sequential(nn.Linear(2*DIGIT_WIDTH+len(RELATIONS),HIDDEN),nn.Tanh(),
                                  nn.Linear(HIDDEN,HIDDEN),nn.Tanh(),
                                  nn.Linear(HIDDEN,len(RELATIONS)))

    def _next(self,state,left,right):
        return self.update(torch.cat((state,self.digit(left),self.digit(right)),-1))

    def transition(self,state,left,right):
        """Raw next-state logits for arbitrary equal-shaped digit batches."""
        if (not _digits(left) or not _digits(right) or left.shape!=right.shape
                or not isinstance(state,torch.Tensor) or state.shape!=(*left.shape,len(RELATIONS))
                or not state.is_floating_point() or state.device!=self.digit.weight.device
                or left.device!=state.device or right.device!=state.device):
            raise ValueError("invalid digit transition inputs")
        if (not torch.isfinite(state).all() or not (state>=0).all()
                or not torch.allclose(state.sum(-1),torch.ones_like(state.sum(-1)),rtol=1e-5,atol=1e-6)):
            raise ValueError("expected finite normalized relation distributions")
        return self._next(state.to(self.digit.weight.dtype),left.long(),right.long())

    def forward(self,left,right,lengths=None,*,hard=False):
        """MSD-first raw digit sequences, [B,T]; optional right-aligned lengths.

        Hard mode consumes a one-hot argmax at each subsequent step; soft mode
        consumes the full differentiable distribution. Raw logits are returned
        in both cases. Skip states are fixed-equal padding, never supervision.
        """
        if (not _digits(left) or not _digits(right) or left.ndim!=2 or left.shape!=right.shape
                or not left.shape[0] or not left.shape[1] or left.device!=self.digit.weight.device
                or right.device!=left.device or type(hard) is not bool):
            raise ValueError("expected equal-shaped nonempty integer digit matrices [B,T]")
        a,b=left.long(),right.long()
        n,t=a.shape
        if lengths is None:
            valid=torch.ones((n,t),dtype=torch.bool,device=a.device)
        else:
            if (not isinstance(lengths,torch.Tensor) or lengths.shape!=(n,)
                    or lengths.dtype not in (torch.int8,torch.uint8,torch.int16,torch.int32,torch.int64)
                    or lengths.device!=a.device or not ((1<=lengths)&(lengths<=t)).all()):
                raise ValueError("lengths must select 1..T actual suffix digits")
            valid=torch.arange(t,device=a.device)[None,:]>=t-lengths.long()[:,None]
        state=F.one_hot(torch.full((n,),EQUAL,device=a.device),len(RELATIONS)).to(self.digit.weight.dtype)
        baseline=(state*2-1)*20
        logits=[];probs=[]
        for j in range(t):
            z=self._next(state,a[:,j],b[:,j])
            p=(F.one_hot(z.argmax(-1),len(RELATIONS)).to(z.dtype)
               if hard else z.softmax(-1))
            keep=valid[:,j,None]
            state=torch.where(keep,p,state)
            logits.append(torch.where(keep,z,baseline))
            probs.append(state)
        trace=torch.stack(logits,dim=1)
        return {"logits":trace[:,-1],"terminal_logits":trace[:,-1],"prefix_logits":trace,
                "state_probs":torch.stack(probs,dim=1),"valid_mask":valid}


Model=Cell
DigitRelationCell=Cell

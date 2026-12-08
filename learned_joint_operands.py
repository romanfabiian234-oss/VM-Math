"""Joint neural operand binding: score a pair before committing to either slot."""
import torch
from torch import nn
from torch.nn import functional as F

from learned_trace_planner import choice
from train_constant_planner import COUNT,ConstantFactor


class JointFactor(ConstantFactor):
    def __init__(self,v,enabled=True,d=96):
        super().__init__(v,enabled,d)
        # The old right head sees an operand already chosen. The replacement
        # gets separate context and a low-rank interaction between candidates.
        self.right=nn.Sequential(nn.Linear(d+24,d),nn.GELU(),nn.Linear(d,d))
        rank=32
        self.left_link=nn.Linear(d,rank,bias=False)
        self.right_link=nn.Linear(d,rank,bias=False)
        self.pair_link=nn.Linear(d+24,rank,bias=False)

    def forward(self,tok,positions,valid,steps,*,with_joint=False):
        _,pool,actual=self.encode(tok,positions,valid)
        return self.rollout(pool,actual,valid,steps,with_joint=with_joint)

    def rollout(self,pool,actual,valid,steps,*,with_joint=False,stop_bias=None):
        bank=torch.cat((actual,self.constants.weight[None].expand(len(pool),-1,-1)),1)
        visible=F.pad(valid,(0,COUNT),value=self.enabled)
        h=self.initial(pool)
        out=[]
        all_joint=[]
        for j in range(steps):
            a=self.op(h)
            if stop_bias is not None:
                a=torch.cat((a[:,:4],a[:,4:]+stop_bias[:,j:j+1]),-1)
            o=choice(a)
            h0=torch.cat((h,self.op_code(o)),-1)
            norm=self.before(bank)
            keys=self.key(norm)
            u=torch.einsum("bd,bkd->bk",self.left(h0),keys)/9.8
            v=torch.einsum("bd,bkd->bk",self.right(h0),keys)/9.8
            gate=self.pair_link(h0).tanh()
            cross=torch.einsum("bid,bjd->bij",self.left_link(norm)*gate[:,None,:],self.right_link(norm))
            scores=(u[:,:,None]+v[:,None,:]+cross/32**.5).masked_fill(
                ~(visible[:,:,None]&visible[:,None,:]),-1e4)
            # The same chosen row determines the right operand. Detached
            # indices are only for output; loss trains the full joint table.
            p=scores.amax(-1)
            i=p.argmax(-1)
            s=scores[torch.arange(len(pool),device=pool.device),i]
            lv=torch.einsum("bk,bkd->bd",choice(p),bank)
            rv=torch.einsum("bk,bkd->bd",choice(s),bank)
            move=self.mix(torch.cat((lv,rv,o),-1))
            h=self.update(move,h)
            bank=torch.cat((bank,move[:,None]),1)
            visible=F.pad(visible,(0,1),value=True)
            pad=steps-j
            out.append((a,F.pad(p,(0,pad),value=-1e4),F.pad(s,(0,pad),value=-1e4)))
            if with_joint:
                all_joint.append(F.pad(scores,(0,pad,0,pad),value=-1e4))
        result=tuple(torch.stack(part,1) for part in zip(*out,strict=True))
        return (*result,torch.stack(all_joint,1)) if with_joint else result


def joint_loss(op,scores,gold_op,left,right,commutative=False):
    op_loss=F.cross_entropy(op.flatten(0,1),gold_op.flatten())
    observed=(gold_op>=0)&(gold_op<4)
    if not bool(observed.any()):
        return op_loss
    keep=left[observed].unsqueeze(-1)&right[observed].unsqueeze(-2)
    if commutative:
        sym=((gold_op[observed]==0)|(gold_op[observed]==2))[:,None,None]
        keep=keep|(sym&keep.transpose(-1,-2))
    raw=scores[observed].flatten(1)
    gold=raw.masked_fill(~keep.flatten(1),-1e4)
    return op_loss+1.2*(raw.logsumexp(-1)-gold.logsumexp(-1)).mean()

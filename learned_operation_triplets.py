"""Evaluate pair compatibility under every operation, then reconcile the choice."""
import torch
from torch import nn
from torch.nn import functional as F

from learned_joint_operands import JointFactor
from learned_trace_planner import choice
from train_constant_planner import COUNT


class OperationTriplets(JointFactor):
    def __init__(self,v,enabled,fusion,d=96,*,support=None):
        if d not in (96,128):
            raise ValueError("unregistered hidden width")
        super().__init__(v,enabled,d=d)
        self.dot_scale=9.8 if d==96 else d**.5
        self.fusion=fusion
        self.reconcile=nn.Parameter(torch.tensor(0.0))
        if support not in (None,"detached","linked"):
            raise ValueError("unregistered support route")
        self.support_route=support
        if support:
            self.support_head=nn.Sequential(nn.Linear(2*d,48),nn.GELU(),nn.Linear(48,1))
            self.support_gain=nn.Parameter(torch.tensor(0.))
        self.register_buffer("possible",torch.eye(5)[:4],persistent=False)

    def forward(self,tok,positions,valid,steps,*,with_joint=False,with_cube=False,with_support=False,first_action=None):
        if first_action is not None and (self.training or first_action.shape!=(len(tok),3)
                                         or first_action.dtype!=torch.long):
            raise ValueError("forced first action is an inference-only [op,left,right] tensor")
        _,pool,actual=self.encode(tok,positions,valid)
        support=None
        if self.support_route:
            support=self.support_head(torch.cat((actual,pool[:,None].expand_as(actual)),-1)).squeeze(-1)
        bank=torch.cat((actual,self.constants.weight[None].expand(len(tok),-1,-1)),1)
        visible=F.pad(valid,(0,COUNT),value=self.enabled)
        h=self.initial(pool)
        op_context=self.op_code(self.possible)[None].expand(len(tok),-1,-1)
        output=[]
        cases=[]
        cubes=[]
        ids=torch.arange(len(tok),device=tok.device)
        for j in range(steps):
            op=self.op(h)
            combine=torch.cat((h[:,None,:].expand(-1,4,-1),op_context),-1)
            x=self.before(bank)
            k=self.key(x)
            u=torch.einsum("bod,bkd->bok",self.left(combine),k)/self.dot_scale
            v=torch.einsum("bod,bkd->bok",self.right(combine),k)/self.dot_scale
            left=self.left_link(x)[:,None]*self.pair_link(combine).tanh()[:,:,None]
            right=self.right_link(x)
            cross=torch.einsum("boid,bjd->boij",left,right)/32**.5
            available=visible[:,None,:,None]&visible[:,None,None,:]
            score=(u[:,:,:,None]+v[:,:,None,:]+cross).masked_fill(~available,-1e4)
            if self.support_route=="linked":
                evidence=2*self.support_gain.tanh().clamp_min(0)*F.logsigmoid(support).clamp_min(-6.)
                evidence=F.pad(evidence,(0,COUNT+j))
                score=(score+evidence[:,None,:,None]+evidence[:,None,None,:]).masked_fill(~available,-1e4)
            if self.fusion:
                log_average=score.flatten(2).logsumexp(-1)-2*visible.sum(-1,keepdim=True).clamp_min(1).log()
                # Center across actions; evidence cannot globally suppress STOP
                # simply because more operands became visible.
                evidence=log_average-log_average.mean(-1,keepdim=True)
                op=torch.cat((op[:,:4]+self.reconcile.tanh()*evidence,op[:,4:]),-1)
            pick=op[:,:4].argmax(-1)
            pair=score[ids,pick]
            p=pair.amax(-1)
            q=pair[ids,p.argmax(-1)]
            lv=torch.einsum("bk,bkd->bd",choice(p),bank)
            rv=torch.einsum("bk,bkd->bd",choice(q),bank)
            action=choice(op)
            if first_action is not None and j==0:
                force_op,force_l,force_r=first_action.unbind(-1)
                if bool(((force_op<0)|(force_op>3)|(force_l<0)|(force_l>=bank.shape[1])|
                         (force_r<0)|(force_r>=bank.shape[1])).any()) or not bool(
                    (visible[ids,force_l]&visible[ids,force_r]).all()):
                    raise ValueError("forced action is outside the visible first-step bank")
                lv,rv=bank[ids,force_l],bank[ids,force_r]
                action=F.one_hot(force_op,num_classes=5).to(dtype=h.dtype)
            move=self.mix(torch.cat((lv,rv,action),-1))
            h=self.update(move,h)
            bank=torch.cat((bank,move[:,None]),1)
            visible=F.pad(visible,(0,1),value=True)
            pad=steps-j
            output.append((op,F.pad(p,(0,pad),value=-1e4),F.pad(q,(0,pad),value=-1e4)))
            if with_joint:
                cases.append(F.pad(pair,(0,pad,0,pad),value=-1e4))
            if with_cube:
                cubes.append(F.pad(score,(0,pad,0,pad),value=-1e4))
        result=tuple(torch.stack(x,1) for x in zip(*output,strict=True))
        if with_joint:
            result=(*result,torch.stack(cases,1))
        if with_cube:
            result=(*result,torch.stack(cubes,1))
        if with_support:
            if support is None:
                raise ValueError("no support head")
            result=(*result,support)
        return result


def triplet_loss(op,cube,gold_op,left,right):
    from learned_joint_operands import joint_loss
    # Selection of the labelled operation is only in this supervised
    # loss. The recurrent trajectory always uses model predictions.
    s=cube.shape[-1]
    pick=gold_op.clamp(0,3)[...,None,None,None].expand(-1,-1,1,s,s)
    conditioned=cube.gather(2,pick).squeeze(2)
    return joint_loss(op,conditioned,gold_op,left,right)

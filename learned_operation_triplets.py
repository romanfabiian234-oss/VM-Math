"""Evaluate pair compatibility under every operation, then reconcile the choice."""
import torch
from torch import nn
from torch.nn import functional as F

from learned_joint_operands import JointFactor
from learned_trace_planner import MENTIONS,choice
from train_constant_planner import COUNT


class OperationTriplets(JointFactor):
    def __init__(self,v,enabled,fusion,d=96,*,support=None,kind_mode=None,step_reading=None,quantity_head=False,rationale_head=False,value_head=False):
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
        if kind_mode not in (None,"aux","linked"):
            raise ValueError("unregistered operand kind route")
        self.kind_mode=kind_mode
        if kind_mode:
            self.kind_head=nn.Linear(d+24,9)
            nn.init.zeros_(self.kind_head.weight)
            nn.init.zeros_(self.kind_head.bias)
        if step_reading not in (None,"static","dynamic"):
            raise ValueError("unregistered step reading mode")
        self.step_reading=step_reading
        if step_reading:
            self.step_query=nn.Linear(d,d,bias=False)
            self.step_key=nn.Linear(d,d,bias=False)
            self.step_value=nn.Linear(d,d,bias=False)
            self.step_read_gain=nn.Parameter(torch.tensor(0.))
        if quantity_head:
            from learned_quantity_supervision import QuantityHead
            self.unit_head=QuantityHead(d)
        if rationale_head:
            from learned_rationale_observer import RationaleObserver
            self.rationale_head=RationaleObserver(d)
        if value_head:
            from learned_latent_register_values import RegisterValueHead
            self.value_head=RegisterValueHead(d)
        self.register_buffer("possible",torch.eye(5)[:4],persistent=False)

    def planner_context(self,tok,positions,valid):
        states,pool,actual=self.encode(tok,positions,valid)
        support=None
        if self.support_route:
            support=self.support_head(torch.cat((actual,pool[:,None].expand_as(actual)),-1)).squeeze(-1)
        if self.step_reading:
            return pool,actual,support,(self.step_key(states),self.step_value(states),tok.ne(0))
        return pool,actual,support

    def forward(self,tok,positions,valid,steps,*,with_joint=False,with_cube=False,with_support=False,first_action=None,anchored=None,with_kind=False,with_unit_states=False,with_action_states=False,first_pointer_bias=None):
        return self.rollout_context(self.planner_context(tok,positions,valid),valid,steps,
                                    with_joint=with_joint,with_cube=with_cube,with_support=with_support,
                                    first_action=first_action,anchored=anchored,with_kind=with_kind,
                                    with_unit_states=with_unit_states,with_action_states=with_action_states,
                                    first_pointer_bias=first_pointer_bias)

    def rollout_context(self,context,valid,steps,*,with_joint=False,with_cube=False,with_support=False,
                        first_action=None,cached_first=None,anchored=None,first_cube_only=False,with_kind=False,
                        capture_steps=(),resume=None,with_unit_states=False,with_action_states=False,first_pointer_bias=None,first_operator_bias=None,register_feedback=None):
        if with_action_states and (not hasattr(self,"rationale_head") or anchored is not None
                                   or resume is not None or first_action is not None or cached_first is not None):
            raise ValueError("rationale observer requires an unforced training rollout")
        if with_unit_states and (not (hasattr(self,"unit_head") or hasattr(self,"value_head")) or resume is not None or cached_first is not None):
            raise ValueError("unit features require the dedicated uncached observer")
        memory=None
        if self.step_reading:
            pool,actual,support,memory=context
            keys,values,text_mask=memory
            anchor_h=self.initial(pool)
        else:
            pool,actual,support=context
        if first_action is not None and (self.training or first_action.shape!=(len(pool),3)
                                         or first_action.dtype!=torch.long):
            raise ValueError("forced first action is an inference-only [op,left,right] tensor")
        if first_cube_only and (not with_cube or self.training):
            raise ValueError("first-only score cache is an inference cube")
        if anchored is not None and (not self.training or first_action is not None or cached_first is not None):
            raise ValueError("checked prefixes may only be used in training")
        if cached_first is not None and (first_action is None or with_joint or with_cube or with_kind):
            raise ValueError("cached first scores require a forced-only continuation")
        start=0
        if capture_steps and (len(set(capture_steps))!=len(capture_steps) or
                              any(type(j) is not int or not 0<=j<steps for j in capture_steps)):
            raise ValueError("invalid snapshot indices")
        if capture_steps and (self.training or first_action is not None or resume is not None):
            raise ValueError("only the original inference can capture snapshots")
        if resume is not None:
            if self.training or first_action is None or capture_steps or anchored is not None:
                raise ValueError("suffix cache requires a forced inference continuation")
            start,h,bank,visible=resume
            if not isinstance(start,int) or not 0<=start<steps or bank.shape[:2]!=(len(pool),valid.shape[1]+COUNT+start) or visible.shape!=bank.shape[:2] or h.shape!=pool.shape:
                raise ValueError("suffix cache shape does not match the original rollout")
        else:
            bank=torch.cat((actual,self.constants.weight[None].expand(len(pool),-1,-1)),1)
            visible=F.pad(valid,(0,COUNT),value=self.enabled)
            h=self.initial(pool)
        if cached_first is not None:
            a,b,c=cached_first
            if a.shape!=(len(pool),5) or b.shape!=(len(pool),bank.shape[1]+steps-start) or c.shape!=b.shape:
                raise ValueError("cached first scores have the wrong bank shape")
        if first_pointer_bias is not None and (cached_first is not None or resume is not None or
                first_pointer_bias.shape!=(len(pool),valid.shape[1],2)):
            raise ValueError("first pointer bias needs an uncached [batch, mentions, left/right] tensor")
        if first_operator_bias is not None and (cached_first is not None or resume is not None or
                first_operator_bias.shape!=(len(pool),4)):
            raise ValueError("first operator bias expects an uncached [batch, four moves] tensor")
        if register_feedback is not None and any(x is not None for x in (cached_first,resume,anchored,first_action)):
            raise ValueError("register feedback needs unforced uncached rollout")
        snapshots={}
        op_context=self.op_code(self.possible)[None].expand(len(pool),-1,-1)
        output=[]
        cases=[]
        cubes=[]
        kinds=[]
        units=[]
        pre_actions=[]
        ids=torch.arange(len(pool),device=pool.device)
        if first_action is not None:
            forced_op,forced_l,forced_r=first_action.unbind(-1)
            if bool(((forced_op<0)|(forced_op>3)|(forced_l<0)|(forced_l>=bank.shape[1])|
                     (forced_r<0)|(forced_r>=bank.shape[1])).any()) or not bool(
                (visible[ids,forced_l]&visible[ids,forced_r]).all()):
                raise ValueError("forced action is outside the visible first-step bank")

        def advance(h,bank,visible,lv,rv,action):
            move=self.mix(torch.cat((lv,rv,action),-1))
            return self.update(move,h),torch.cat((bank,move[:,None]),1),F.pad(visible,(0,1),value=True)

        for j in range(start,steps):
            if with_action_states:
                pre_actions.append(h)
            if j in capture_steps:
                snapshots[j]=(j,h,bank,visible)
            if j==start and cached_first is not None:
                op_0,left_0,right_0=cached_first
                h,bank,visible=advance(h,bank,visible,bank[ids,forced_l],bank[ids,forced_r],
                                       F.one_hot(forced_op,num_classes=5).to(dtype=h.dtype))
                output.append((op_0,left_0,right_0))
                continue
            read_h=h
            if memory is not None:
                query=self.step_query(h if self.step_reading=="dynamic" else anchor_h)
                scores=torch.bmm(keys,query.unsqueeze(2)).squeeze(2)/self.dot_scale
                weights=scores.masked_fill(~text_mask,-1e4).softmax(-1)
                found=torch.bmm(weights.unsqueeze(1),values).squeeze(1)
                read_h=h+self.step_read_gain.tanh()*found
            op=self.op(read_h)
            combine=torch.cat((read_h[:,None,:].expand(-1,4,-1),op_context),-1)
            x=self.before(bank)
            k=self.key(x)
            if register_feedback is not None and j>0:k=register_feedback.affect(k,j)
            u=torch.einsum("bod,bkd->bok",self.left(combine),k)/self.dot_scale
            v=torch.einsum("bod,bkd->bok",self.right(combine),k)/self.dot_scale
            left=self.left_link(x)[:,None]*self.pair_link(combine).tanh()[:,:,None]
            right=self.right_link(x)
            cross=torch.einsum("boid,bjd->boij",left,right)/32**.5
            available=visible[:,None,:,None]&visible[:,None,None,:]
            score=(u[:,:,:,None]+v[:,:,None,:]+cross).masked_fill(~available,-1e4)
            if j==0 and first_pointer_bias is not None:
                du=F.pad(first_pointer_bias[:,:,0],(0,COUNT))
                dv=F.pad(first_pointer_bias[:,:,1],(0,COUNT))
                score=(score+du[:,None,:,None]+dv[:,None,None,:]).masked_fill(~available,-1e4)
            if self.support_route=="linked":
                evidence=2*self.support_gain.tanh().clamp_min(0)*F.logsigmoid(support).clamp_min(-6.)
                evidence=F.pad(evidence,(0,COUNT+j))
                score=(score+evidence[:,None,:,None]+evidence[:,None,None,:]).masked_fill(~available,-1e4)
            if self.kind_mode:
                kl=self.kind_head(combine)
                if with_kind:
                    kinds.append(kl)
                if self.kind_mode=="linked":
                    slot=torch.arange(bank.shape[1],device=bank.device)
                    tag=(slot>=MENTIONS).long()+(slot>=MENTIONS+COUNT).long()
                    group=3*tag[:,None]+tag[None,:]
                    strength=(kl-kl.amax(-1,keepdim=True))[:,:,group]
                    score=(score+.35*strength).masked_fill(~available,-1e4)
            if self.fusion:
                log_average=score.flatten(2).logsumexp(-1)-2*visible.sum(-1,keepdim=True).clamp_min(1).log()
                # Center across actions; evidence cannot globally suppress STOP
                # simply because more operands became visible.
                evidence=log_average-log_average.mean(-1,keepdim=True)
                op=torch.cat((op[:,:4]+self.reconcile.tanh()*evidence,op[:,4:]),-1)
            if j==0 and first_operator_bias is not None:
                op=torch.cat((op[:,:4]+first_operator_bias,op[:,4:]),-1)
            pick=op[:,:4].argmax(-1)
            pair=score[ids,pick]
            p=pair.amax(-1)
            q=pair[ids,p.argmax(-1)]
            lv=torch.einsum("bk,bkd->bd",choice(p),bank)
            rv=torch.einsum("bk,bkd->bd",choice(q),bank)
            action=choice(op)
            if first_action is not None and j==start:
                lv,rv=bank[ids,forced_l],bank[ids,forced_r]
                action=F.one_hot(forced_op,num_classes=5).to(dtype=h.dtype)
            if anchored is not None:
                reference,labeled_left,labeled_right,prefix_lengths=anchored
                label=reference[:,j]
                k=bank.shape[1]
                # Gold pointers only constrain a training state transition;
                # predictions and the loss above are still unconstrained.
                eligible=(labeled_left[:,j,:k]&visible)[:,:,None]&(labeled_right[:,j,:k]&visible)[:,None,:]
                anchor=(label>=0)&(label<4)&(prefix_lengths>j)&eligible.flatten(1).any(1)
                ref_pair=score[ids,label.clamp(0,3)]
                best=ref_pair.masked_fill(~eligible,-1e8).flatten(1).argmax(1)
                l_gold,r_gold=best//k,best%k
                lv=torch.where(anchor[:,None],bank[ids,l_gold],lv)
                rv=torch.where(anchor[:,None],bank[ids,r_gold],rv)
                one=F.one_hot(label.clamp(0,4),num_classes=5).to(dtype=h.dtype)
                action=torch.where(anchor[:,None],one,action)
            h,bank,visible=advance(h,bank,visible,lv,rv,action)
            if register_feedback is not None:
                register_feedback.observe(j,op.argmax(-1),p.argmax(-1),q.argmax(-1))
            if with_unit_states:
                units.append(bank[:,-1])
            pad=steps-j
            output.append((op,F.pad(p,(0,pad),value=-1e4),F.pad(q,(0,pad),value=-1e4)))
            if with_joint:
                cases.append(F.pad(pair,(0,pad,0,pad),value=-1e4))
            if with_cube and (not first_cube_only or j==0):
                cubes.append(F.pad(score,(0,pad,0,pad),value=-1e4))
        result=tuple(torch.stack(x,1) for x in zip(*output,strict=True))
        if with_joint:
            result=(*result,torch.stack(cases,1))
        if with_cube:
            result=(*result,torch.stack(cubes,1))
        if with_kind:
            if not kinds:
                raise ValueError("no operand kind predictions")
            result=(*result,torch.stack(kinds,1))
        if with_support:
            if support is None:
                raise ValueError("no support head")
            result=(*result,support)
        if capture_steps:
            result=(*result,snapshots)
        if with_unit_states:
            result=(*result,(actual,torch.stack(units,1)))
        if with_action_states:
            result=(*result,torch.stack(pre_actions,1))
        return result


def triplet_loss(op,cube,gold_op,left,right):
    from learned_joint_operands import joint_loss
    # Selection of the labelled operation is only in this supervised
    # loss. The recurrent trajectory always uses model predictions.
    s=cube.shape[-1]
    pick=gold_op.clamp(0,3)[...,None,None,None].expand(-1,-1,1,s,s)
    conditioned=cube.gather(2,pick).squeeze(2)
    return joint_loss(op,conditioned,gold_op,left,right)

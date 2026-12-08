"""Matched V79 joint operand pair model, with additive interaction control."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from neural_gsm8k_two_step_planner import WIDTH
from neural_grounded_dag_v79 import (
    MAX_STEPS,MIN_STEPS,OPS,Model as _V79,_prob,collate,targets,
)

RANK=8
ARMS=("active","control")


class Model(_V79):
    """Same contextual slots, unaries, recurrent heads, and gain in both arms."""

    def __init__(self,arm="active",*,allow_same_ref=True):
        if arm not in ARMS:raise ValueError("arm must be active or control")
        super().__init__("conditioned",allow_same_ref=allow_same_ref)
        self.joint_arm=arm
        self.pair_l=nn.Linear(2*WIDTH,RANK)
        self.pair_r=nn.Linear(2*WIDTH,RANK)
        self.query_l=nn.Linear(2*WIDTH,RANK)
        self.query_r=nn.Linear(2*WIDTH,RANK)
        self.pair_gain=nn.Parameter(torch.zeros(()))

    def compatibility(self,bank,q):
        l=(self.pair_l(bank)+self.query_l(q)[:,None,:]).tanh()
        r=(self.pair_r(bank)+self.query_r(q)[:,None,:]).tanh()
        return torch.bmm(l,r.transpose(1,2))/(RANK**.5)

    def pair_component(self,interactions,allowed):
        """Control is the additive (row plus column) mean of the same matrix."""
        if interactions.shape!=allowed.shape or allowed.dtype!=torch.bool:
            raise ValueError("invalid pair compatibility mask")
        masked=interactions.masked_fill(~allowed,0.)
        row=masked.sum(-1,keepdim=True)/allowed.sum(-1,keepdim=True).clamp_min(1)
        col=masked.sum(-2,keepdim=True)/allowed.sum(-2,keepdim=True).clamp_min(1)
        overall=masked.sum((1,2),keepdim=True)/allowed.sum((1,2),keepdim=True).clamp_min(1)
        additive=row+col-overall
        return interactions if self.joint_arm=="active" else additive

    def forward(self,words,parts,mask,question,num_pos,num_mask,*,dynamic=False):
        b,w,k=parts.shape
        if dynamic and b!=1:raise ValueError("dynamic STOP is single-episode")
        if not 1<=num_pos.shape[1]<=16:
            raise ValueError("raw physical numeral slots exceed capacity")
        chars=F.embedding_bag(parts.reshape(b*w,k),self.char.weight,
                              mode="mean",padding_idx=0).reshape(b,w,WIDTH)
        emb=self.word(words)+chars
        coord=torch.arange(w,device=words.device)
        numeric=((num_pos[...,None]==coord)&num_mask[...,None]).any(1)
        emb=torch.where(numeric[...,None],self.number,emb)
        features=torch.cat((emb,question[...,None].to(emb.dtype)),-1)
        seq=nn.utils.rnn.pack_padded_sequence(features,mask.sum(1).cpu(),
                                              batch_first=True,enforce_sorted=False)
        seq,_=self.encoder(seq)
        z,_=nn.utils.rnn.pad_packed_sequence(seq,batch_first=True,total_length=w)
        q=(z*question[...,None]).sum(1)/question.sum(1,keepdim=True).clamp_min(1)
        d=(z*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        visible=z.gather(1,num_pos[...,None].expand(-1,-1,2*WIDTH))
        state=self.initial(torch.cat((d,q),-1)).tanh()
        slots=[]
        heads={key:[] for key in ("left_logits","right_logits","operator_logits","stop_logits","candidate_mask","joint_logits","joint_mask")}
        for t in range(MAX_STEPS):
            empty=visible.new_zeros((b,MAX_STEPS-len(slots),2*WIDTH))
            bank=torch.cat((visible,*[slot[:,None] for slot in slots],empty),1)
            present=torch.arange(MAX_STEPS,device=words.device)[None,:]<t
            candidate=torch.cat((num_mask,present.expand(b,-1)),1)
            keys=self.source_keys(bank)
            step=self.step.weight[t].expand(b,-1)
            query=torch.cat((state,step,q),-1)
            l=(keys*self.left_query(query)[:,None]).sum(-1)/(WIDTH**.5)
            l=l.masked_fill(~candidate,-1e9)
            lp=_prob(l,candidate)
            left=torch.bmm(lp[:,None],bank).squeeze(1)
            # Same head and context-width input: only the dependency on the
            # first port's soft selected context is removed in the control.
            context=left
            r=(keys*self.right_query(torch.cat((query,context),-1))[:,None]).sum(-1)/(WIDTH**.5)
            r=r.masked_fill(~candidate,-1e9)
            if not self.allow_same_ref:
                # Optional distinct-only diagnostic; real verified corpus
                # deliberately allows repeated raw/prior sources in both arms.
                r=r+torch.log1p(-lp.clamp(max=1-1e-6))
                r=r.masked_fill(~candidate,-1e9)
            possible=candidate[:,:,None]&candidate[:,None,:]
            if not self.allow_same_ref:
                possible=possible&~torch.eye(bank.shape[1],device=bank.device,dtype=torch.bool)[None]
            pair=self.compatibility(bank,q)
            delta=self.pair_component(pair,possible)
            joint=(l[:,:,None]+r[:,None,:]+self.pair_gain*delta).masked_fill(~possible,-1e9)
            jp=_prob(joint.flatten(1),possible.flatten(1)).reshape_as(joint)
            left=torch.bmm(jp.sum(-1)[:,None],bank).squeeze(1)
            right=torch.bmm(jp.sum(-2)[:,None],bank).squeeze(1)
            op=self.operator(torch.cat((state,step,q,left,right),-1))
            slot=self.slot(torch.cat((state,left,right,op.softmax(-1)),-1))
            state=self.cell(slot,state)
            stop=self.termination(torch.cat((state,slot),-1))
            slots.append(slot)
            for key,value in zip(heads,(l,r,op,stop,candidate,joint,possible)):
                heads[key].append(value)
            if dynamic:
                if not torch.isfinite(stop).all():
                    raise ValueError("nonfinite termination head")
                # A later decoder validates MIN_STEPS instead of silently
                # fixing a premature learned STOP or forcing a cap STOP.
                if int(stop[0].argmax())==1:
                    break
        result={k:torch.stack(v,1) for k,v in heads.items()}
        if dynamic:result["runtime_steps"]=len(slots)
        return result


def joint_pair_loss(out,packed_targets):
    """One unscaled joint CE over executed verified steps, and detached receipt."""
    h=out["joint_logits"];mask=out["joint_mask"]
    if h.ndim!=4 or h.shape[-1]!=h.shape[-2] or mask.shape!=h.shape or mask.dtype!=torch.bool:
        raise ValueError("invalid pair-logit lattice")
    l=packed_targets["left"].to(h.device);r=packed_targets["right"].to(h.device)
    if l.shape!=h.shape[:2] or r.shape!=l.shape or l.dtype!=torch.long or r.dtype!=torch.long:
        raise ValueError("bad packed pair targets")
    keep=l!=-1
    if not torch.equal(keep,r!=-1):
        raise ValueError("target pair must include both ports")
    a,b=l[keep],r[keep]
    if not len(a):
        return h.reshape(-1)[:0].sum(),dict(labeled_pairs=0,exact_pairs=0,pair_ce=0.)
    w=h.shape[-1]
    if not ((0<=a)&(a<w)&(0<=b)&(b<w)).all():
        raise ValueError("operand label outside joint lattice")
    m=mask[keep].flatten(1);y=a*w+b;x=h[keep].flatten(1)
    if not m.gather(1,y[:,None]).all() or not torch.isfinite(x[m]).all():
        raise ValueError("verified pair includes unavailable or future reference")
    x=x.masked_fill(~m,float("-inf"))
    loss=F.cross_entropy(x,y)
    return loss,dict(labeled_pairs=len(y),exact_pairs=int((x.argmax(-1)==y).sum()),
                     pair_ce=float(loss.detach()))


def choose(logits,num_count=None,*,row=0,allow_same_ref=True):
    """Truth-free joint argmax through the same fail-closed V79 STOP contract."""
    if type(row) is not int or row<0 or type(allow_same_ref) is not bool:
        raise ValueError("invalid batch row or reference policy")
    def item(k,ndim):
        x=logits[k]
        if x.ndim!=ndim or row>=len(x):raise ValueError("bad joint model output")
        return x[row].detach()
    joint,legal=item("joint_logits",4),item("joint_mask",4)
    candidate=item("candidate_mask",3);op=item("operator_logits",3);stop=item("stop_logits",3)
    t,w,w2=joint.shape;raw=w-MAX_STEPS
    if (not 1<=t<=MAX_STEPS or w!=w2 or not 1<=raw<=16
            or candidate.shape!=(t,w) or candidate.dtype!=torch.bool
            or legal.shape!=joint.shape or legal.dtype!=torch.bool
            or op.shape!=(t,len(OPS)) or stop.shape!=(t,2)
            or any(not z.is_floating_point() or not torch.isfinite(z).all() for z in (joint,op,stop))):
        raise ValueError("invalid pair/STOP shapes or scores")
    n=raw if num_count is None else num_count
    if type(n) is not int or not 0<=n<=raw:
        raise ValueError("invalid observed numeric count")
    base=dict(plan=None,status="refused",reason=None,model_steps=t,decoded_steps=0,
              operand_pairs_scored=0,positive_domain_not_checked=True,allow_same_ref=allow_same_ref)
    if "runtime_steps" in logits and logits["runtime_steps"]!=t:
        return {**base,"reason":"inconsistent_dynamic_receipt"}
    if candidate[:,n:raw].any() or not torch.equal(candidate[:,:raw],candidate[:1,:raw].expand(t,-1)):
        return {**base,"reason":"inconsistent_physical_availability"}
    diag=torch.eye(w,device=joint.device,dtype=torch.bool)
    path=[]
    def ref(i):return ("raw",i) if i<raw else ("step",i-raw)
    for j in range(t):
        if not torch.equal(candidate[j,raw:],torch.arange(MAX_STEPS,device=joint.device)<j):
            return {**base,"reason":"invalid_future_slot_mask"}
        pair=candidate[j,:,None]&candidate[j,None,:]
        if not allow_same_ref:pair=pair&~diag
        if not torch.equal(pair,legal[j]):
            return {**base,"reason":"inconsistent_joint_availability"}
        if not pair.any():return {**base,"reason":"too_few_references_for_policy"}
        idx=int(joint[j].masked_fill(~pair,float("-inf")).argmax())
        a,b=divmod(idx,w)
        path.append(dict(op=OPS[int(op[j].argmax())],left=ref(a),right=ref(b)))
        base["operand_pairs_scored"]+=int(pair.sum())
        base["decoded_steps"]+=1
        if int(stop[j].argmax())==1:
            if j+1<MIN_STEPS:return {**base,"reason":"premature_stop"}
            return {**base,"plan":path,"status":"selected","reason":"learned_stop"}
    return {**base,"reason":"no_learned_stop_within_bound"}


JointDAGModel=Model

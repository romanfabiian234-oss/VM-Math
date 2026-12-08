"""Learned depth routing with actual early stop for mixed 2/3-stage plans."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from neural_gsm8k_two_step_planner import WIDTH,choose as _choose2
from neural_three_step_story_recurrent import (
    Model as _Recurrent, OPS, OPERATORS, POINTERS, _soft, choose as _choose3, collate,
)

DEPTHS=(2,3)


class Model(_Recurrent):
    """The static training path computes both depths without teacher routing."""
    def __init__(self,arm="carry"):
        super().__init__(arm)
        self.depth=nn.Linear(4*WIDTH,len(DEPTHS))

    def forward(self,words,parts,mask,question,num_pos,num_mask,*,dynamic=False):
        batch,w,k=parts.shape
        if dynamic and batch!=1:
            raise ValueError("dynamic inference expects one episode")
        chars=F.embedding_bag(parts.reshape(batch*w,k),self.char.weight,
                              mode="mean",padding_idx=0).reshape(batch,w,WIDTH)
        emb=self.word(words)+chars
        ids=torch.arange(w,device=words.device)
        numeric=((num_pos[...,None]==ids)&num_mask[...,None]).any(1)
        emb=torch.where(numeric[...,None],self.number,emb)
        f=torch.cat((emb,question[...,None].to(emb.dtype)),-1)
        p=nn.utils.rnn.pack_padded_sequence(f,mask.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        p,_=self.encoder(p)
        z,_=nn.utils.rnn.pad_packed_sequence(p,batch_first=True,total_length=w)
        qa=(z*question[...,None]).sum(1)/question.sum(1,keepdim=True).clamp_min(1)
        doc=(z*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        pooled=torch.cat((doc,qa),-1)
        d=self.depth(pooled)
        if dynamic:
            if not torch.isfinite(d).all():
                raise ValueError("nonfinite learned depth logits")
            step_count=DEPTHS[int(d[0].argmax())]
        else:
            step_count=3
        candidates=z.gather(1,num_pos[...,None].expand(-1,-1,2*WIDTH))
        ptr=self.init_ptr(torch.cat((candidates,qa[:,None,:].expand_as(candidates)),-1)).squeeze(-1)
        ptr=ptr.masked_fill(~num_mask,-1e9)
        init=self.init_state(pooled).tanh()
        prev=_soft(ptr,candidates,num_mask)
        keys=self.numeric_keys(candidates)
        out={"initial":ptr,"depth_logits":d}
        state=init
        for j in range(step_count):
            step=self.step_embedding.weight[j].expand(batch,-1)
            x=torch.cat((self.prev_value(prev),step),-1)
            state=self.cell(x,state if self.arm=="carry" else init)
            scores=(keys*self.step_query(state)[:,None,:]).sum(-1)/(WIDTH**.5)
            scores=scores.masked_fill(~num_mask,-1e9)
            prev=_soft(scores,candidates,num_mask)
            out[POINTERS[j+1]]=scores
            out[OPERATORS[j]]=self.operator(torch.cat((state,prev),-1))
        if dynamic:
            out.update(runtime_steps=step_count,predicted_depth=step_count)
        return out

    @torch.inference_mode()
    def predict(self,num_count=None,**batch):
        return choose_dynamic(self(**batch,dynamic=True),num_count=num_count)


def targets(plans,num_counts=None):
    plans=list(plans)
    ns=[None]*len(plans) if num_counts is None else list(num_counts)
    if not plans or len(ns)!=len(plans):raise ValueError("invalid target batch")
    result={k:[] for k in (*POINTERS,*OPERATORS,"depth")}
    for plan,n in zip(plans,ns):
        if not isinstance(plan,(tuple,list)) or len(plan) not in (5,7):
            raise ValueError("expected two- or three-step training plan")
        ptr=list(plan[::2]);ops=list(plan[1::2]);d=len(ops)
        if (any(type(j) is not int or j<0 for j in ptr) or len(set(ptr))!=len(ptr)
                or any(o not in OPS for o in ops)
                or (n is not None and (type(n) is not int or max(ptr)>=n))):
            raise ValueError("invalid or repeated physical target source")
        opids=[OPS.index(o) for o in ops]
        if d==2:
            ptr.append(-1);opids.append(-1)
        for k,v in zip((*POINTERS,*OPERATORS,"depth"),(*ptr,*opids,d-2)):
            result[k].append(v)
    return {k:torch.tensor(v,dtype=torch.long) for k,v in result.items()}


def loss_parts(logits,prepared):
    """Return separately normalized plan and depth CE losses."""
    d=logits["depth_logits"]
    label={k:x.to(d.device) for k,x in prepared.items()}
    z=label["depth"]
    if d.ndim!=2 or d.shape!=(len(z),2) or z.dtype!=torch.long or not len(z) or not ((z==0)|(z==1)).all():
        raise ValueError("invalid depth labels")
    p=[];o=[]
    for a,group in ((p,POINTERS),(o,OPERATORS)):
        for k in group:
            y=label[k]
            active=(z==1) if k in ("operand3","op3") else torch.ones_like(z,dtype=torch.bool)
            if not torch.equal(active,y!=-1):
                raise ValueError("target mask disagrees with supplied depth")
            a.append(F.cross_entropy(logits[k],y,reduction="none",ignore_index=-1))
    depth=(z+2).to(d.dtype)
    plan=(sum(p)/(depth+1)+sum(o)/depth).mean()
    return plan,F.cross_entropy(d,z)

def training_loss(logits,prepared,*,depth_weight=1.):
    """Each row averages its own active pointers and active operators."""
    if type(depth_weight) not in (float,int) or not math.isfinite(depth_weight) or depth_weight<0:
        raise ValueError("invalid depth weight")
    plan,depth=loss_parts(logits,prepared)
    return plan+depth_weight*depth


def choose_at_depth(logits,depth,num_count=None,*,row=0):
    if type(depth) is not int or depth not in DEPTHS:
        raise ValueError("depth must be 2 or 3")
    chosen=(_choose2 if depth==2 else _choose3)(logits,num_count=num_count,row=row)
    return {**chosen,"plan_depth":depth}


def choose_dynamic(logits,num_count=None):
    """Use the actual single-episode forward receipt, never a static label."""
    d=logits.get("predicted_depth");steps=logits.get("runtime_steps")
    raw=logits.get("depth_logits")
    if (type(d) is not int or d not in DEPTHS or type(steps) is not int or d!=steps
            or raw is None or raw.shape!=(1,2) or not torch.isfinite(raw).all()
            or DEPTHS[int(raw[0].argmax())]!=d
            or (("operand3" in logits or "op3" in logits) != (d==3))):
        raise ValueError("dynamic decoder requires a genuine depth/step receipt")
    return {**choose_at_depth(logits,d,num_count), "actual_steps":steps,
            "predicted_depth":d,"depth_probability":float(raw.detach()[0].softmax(-1)[d-2])}


MixedDepthStoryPlanner=Model

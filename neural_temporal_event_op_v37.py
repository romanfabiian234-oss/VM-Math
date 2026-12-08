"""V37 explicit event-local operator features used by the main planner."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from neural_gsm8k_two_step_planner import WIDTH
from neural_temporal_precedence_v34 import (
    DEPTHS, Model as _Precedence, anchor_targets, choose_at_depth, choose_dynamic,
    collate, loss_parts, precedence_loss, precedence_targets, targets, training_loss,
)
from neural_three_step_story_recurrent import OPS, OPERATORS, POINTERS, _soft


def event_operator_targets(event_orders,event_ops,num_mask):
    """Training-only labels for verified adjustment events, never opening."""
    if not isinstance(num_mask,torch.Tensor) or num_mask.ndim!=2 or num_mask.dtype!=torch.bool:
        raise ValueError("expected physical candidate mask")
    batch,wide=num_mask.shape
    if len(event_orders)!=batch or len(event_ops)!=batch:
        raise ValueError("inconsistent event annotation batch")
    result=torch.full((batch,wide),-1,dtype=torch.long,device=num_mask.device)
    for b,(order,ops) in enumerate(zip(event_orders,event_ops)):
        if (not isinstance(order,(list,tuple)) or len(order)!=4 or len(set(order))!=4
                or any(type(i) is not int or not 0<=i<wide or not bool(num_mask[b,i]) for i in order)
                or not isinstance(ops,(list,tuple)) or len(ops)!=3 or any(o not in OPS for o in ops)):
            raise ValueError("expected opening plus three verified physical adjustments")
        result[b,list(order[1:])]=torch.tensor([OPS.index(o) for o in ops],device=result.device)
    return result


def event_operator_loss(logits,labels):
    """Direct event-local classification auxiliary, no label in forward."""
    if logits.ndim!=3 or logits.shape[-1]!=len(OPS) or labels.shape!=logits.shape[:-1] or labels.dtype!=torch.long:
        raise ValueError("unexpected event-operator logits or targets")
    labels=labels.to(logits.device)
    if not ((labels>=-1)&(labels<len(OPS))).all():
        raise ValueError("invalid event-operator class")
    active=labels!=-1
    if not active.any():
        return logits.reshape(-1)[:0].sum()
    return F.cross_entropy(logits[active],labels[active])


class Model(_Precedence):
    """Architecture shared by active and detached auxiliary supervision."""

    def __init__(self,arm="event-op",*,correction_weight=.5):
        if (type(correction_weight) not in (int,float) or not math.isfinite(correction_weight)
                or correction_weight not in (0.,.5)):
            raise ValueError("use .5 treatment or 0. neutral parity diagnostic")
        super().__init__(arm)
        self.correction_weight=float(correction_weight)
        self.event_operator=nn.Sequential(nn.Linear(2*WIDTH,WIDTH),nn.Tanh(),nn.Linear(WIDTH,len(OPS)))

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
        raw=z.gather(1,num_pos[...,None].expand(-1,-1,2*WIDTH))
        precedence,rank=self.precedence(raw,num_mask)
        candidates=raw+self.temporal_rank(rank[...,None])
        event_ops=self.event_operator(candidates)
        anchor=(self.anchor_key(candidates)*self.anchor_query(qa)[:,None,:]).sum(-1)/(WIDTH**.5)
        anchor=anchor.masked_fill(~num_mask,-1e9)
        attending=_soft(anchor,candidates,num_mask)
        d=self.depth(torch.cat((pooled,attending),-1))
        if dynamic:
            if not torch.isfinite(d).all():raise ValueError("nonfinite learned depth logits")
            count=DEPTHS[int(d[0].argmax())]
        else:
            count=3
        ptr=self.init_ptr(torch.cat((candidates,qa[:,None,:].expand_as(candidates)),-1)).squeeze(-1)
        ptr=ptr.masked_fill(~num_mask,-1e9)
        state=self.init_state(pooled).tanh()
        prev=_soft(ptr,candidates,num_mask)
        keys=self.numeric_keys(candidates)
        out={"initial":ptr,"depth_logits":d,"anchor_logits":anchor,
             "precedence_logits":precedence,"temporal_ranks":rank,
             "event_operator_logits":event_ops.masked_fill(~num_mask[...,None],-1e9)}
        for j in range(count):
            step=self.step_embedding.weight[j].expand(batch,-1)
            x=torch.cat((self.prev_value(prev),step),-1)
            state=self.cell(x,state)
            scores=(keys*self.step_query(state)[:,None,:]).sum(-1)/(WIDTH**.5)
            scores=scores.masked_fill(~num_mask,-1e9)
            prev=_soft(scores,candidates,num_mask)
            out[POINTERS[j+1]]=scores
            recurrent_op=self.operator(torch.cat((state,prev),-1))
            correction=_soft(scores,event_ops,num_mask)
            out[OPERATORS[j]]=recurrent_op+self.correction_weight*correction
        if dynamic:
            out.update(runtime_steps=count,predicted_depth=count)
        return out


TemporalEventOperatorModel=Model

"""Ordered operand-pair lexical/operator grounding for mixed-depth plans."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from neural_gsm8k_two_step_planner import WIDTH
from neural_temporal_event_op_v37 import (
    DEPTHS, Model as _V37, anchor_targets, choose_at_depth, choose_dynamic, collate,
    event_operator_loss, event_operator_targets,loss_parts,precedence_loss,
    precedence_targets,targets,training_loss,
)
from neural_three_step_story_recurrent import OPS, OPERATORS, POINTERS, _soft


def expected_pair_logits(initial,first,pair_logits,valid_pairs):
    """Weighted expectation on the product posterior conditioned on distinctness."""
    if (initial.shape!=first.shape or initial.ndim!=2
            or pair_logits.shape!=(len(initial),initial.shape[1],initial.shape[1],len(OPS))
            or valid_pairs.shape!=pair_logits.shape[:-1] or valid_pairs.dtype!=torch.bool):
        raise ValueError("incompatible ordered pair candidates")
    # Normalize in log space so that overwhelmingly repeated independent
    # maxima cannot numerically erase a valid legal pair.
    possible=valid_pairs.flatten(1).any(1)
    pair=(initial[:,:,None]+first[:,None,:]).masked_fill(~valid_pairs,float("-inf"))
    flat=pair.flatten(1)
    flat=torch.where(possible[:,None],flat,torch.zeros_like(flat))
    p=flat.softmax(-1).reshape_as(pair)*valid_pairs
    return (pair_logits*p[...,None]).sum(dim=(1,2))


def pair_operator_loss(logits,source_a,source_b,class_ids,num_mask=None):
    """Training-only CE on one verified ordered START/event1 pair per row."""
    if (logits.ndim!=4 or logits.shape[1]!=logits.shape[2] or logits.shape[-1]!=len(OPS)
            or any(x.shape!=(len(logits),) or x.dtype!=torch.long for x in (source_a,source_b,class_ids))):
        raise ValueError("invalid ordered-pair training tensors")
    a,b,y=(v.to(logits.device) for v in (source_a,source_b,class_ids))
    n=logits.shape[1]
    if not ((a>=0)&(a<n)&(b>=0)&(b<n)&(a!=b)&(y>=0)&(y<len(OPS))).all():
        raise ValueError("invalid physical pair or op class")
    ix=torch.arange(len(logits),device=logits.device)
    if num_mask is not None:
        if num_mask.shape!=logits.shape[:2] or num_mask.dtype!=torch.bool:
            raise ValueError("invalid physical number mask")
        m=num_mask.to(logits.device)
        if not (m[ix,a]&m[ix,b]).all():raise ValueError("ordered pair includes padding")
    if not len(y):return logits.reshape(-1)[:0].sum()
    return F.cross_entropy(logits[ix,a,b],y)


class Model(_V37):
    """Same learned ordered-pair residual in both auxiliary-loss arms."""

    def __init__(self,arm="pair-op",*,pair_correction_weight=.5):
        if type(pair_correction_weight) not in (int,float) or pair_correction_weight not in (0.,.5):
            raise ValueError("use .5 treatment or 0. neutral diagnostic")
        super().__init__(arm)
        self.pair_correction_weight=float(pair_correction_weight)
        self.pair_left=nn.Linear(2*WIDTH,WIDTH)
        self.pair_right=nn.Linear(2*WIDTH,WIDTH)
        self.pair_query=nn.Linear(2*WIDTH,WIDTH,bias=False)
        self.pair_op=nn.Linear(WIDTH,len(OPS))

    def operand_pair_ops(self,candidates,question):
        left=self.pair_left(candidates)
        right=self.pair_right(candidates)
        q=self.pair_query(question)
        states=(left[:,:,None,:]+right[:,None,:,:]+q[:,None,None,:]).tanh()
        return self.pair_op(states)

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
        pair_ops=self.operand_pair_ops(candidates,qa)
        n=num_pos.shape[1]
        pair_mask=(num_mask[:,:,None]&num_mask[:,None,:])&~torch.eye(
            n,dtype=torch.bool,device=num_mask.device)[None]
        reported=pair_ops.masked_fill(~pair_mask[...,None],-1e9)
        state=self.init_state(pooled).tanh()
        prev=_soft(ptr,candidates,num_mask)
        keys=self.numeric_keys(candidates)
        out={"initial":ptr,"depth_logits":d,"anchor_logits":anchor,
             "precedence_logits":precedence,"temporal_ranks":rank,
             "event_operator_logits":event_ops.masked_fill(~num_mask[...,None],-1e9),
             "operand_pair_operator_logits":reported,"pair_operator_logits":reported}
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
            op=recurrent_op+self.correction_weight*correction
            if j==0:
                op=op+self.pair_correction_weight*expected_pair_logits(ptr,scores,pair_ops,pair_mask)
            out[OPERATORS[j]]=op
        if dynamic:
            out.update(runtime_steps=count,predicted_depth=count)
        return out


AuthenticPairOperatorModel=Model

"""Learned antisymmetric temporal precedence feeding planner candidate ranks."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from neural_gsm8k_two_step_planner import WIDTH
from neural_temporal_anchor_depth_v33 import (
    DEPTHS, Model as _Anchor, anchor_targets, choose_at_depth, choose_dynamic,
    collate, loss_parts, targets, training_loss,
)
from neural_three_step_story_recurrent import OPERATORS,POINTERS,_soft


def precedence_targets(orders,num_mask):
    """Offline supervised comparisons from verified chronological number IDs.

    A supplied sequence is an order over only its labeled physical IDs; all
    other pairs stay unsupervised. A single canonical direction per unordered
    pair avoids duplicate supervision. No position-order heuristic is applied.
    """
    if not isinstance(num_mask,torch.Tensor) or num_mask.ndim!=2 or num_mask.dtype!=torch.bool:
        raise ValueError("expected physical candidate mask [B,N]")
    b,n=num_mask.shape
    if len(orders)!=b:raise ValueError("chronology batch size disagrees")
    labels=torch.zeros((b,n,n),dtype=torch.float32,device=num_mask.device)
    valid=torch.zeros_like(labels,dtype=torch.bool)
    for batch,order in enumerate(orders):
        if order is None:continue
        if (not isinstance(order,(list,tuple)) or any(type(i) is not int or not 0<=i<n for i in order)
                or len(set(order))!=len(order) or any(not bool(num_mask[batch,i]) for i in order)):
            raise ValueError("invalid chronological physical IDs")
        for k,i in enumerate(order):
            for j in order[k+1:]:
                a,c=min(i,j),max(i,j)
                valid[batch,a,c]=True
                labels[batch,a,c]=float(a==i)
    return labels,valid


def precedence_loss(logits,labels,valid):
    """Auxiliary BCE only on verified unordered pairs."""
    if logits.shape!=labels.shape or logits.shape!=valid.shape or valid.dtype!=torch.bool:
        raise ValueError("incompatible precedence supervision")
    valid=valid.to(logits.device)
    labels=labels.to(device=logits.device,dtype=logits.dtype)
    x,y=logits[valid],labels[valid]
    if not x.numel():return logits.reshape(-1)[:0].sum()
    if not torch.isfinite(x).all() or not ((y==0)|(y==1)).all():
        raise ValueError("nonfinite precedence or invalid binary targets")
    return F.binary_cross_entropy_with_logits(x,y)


class Model(_Anchor):
    """One shared topology; isolated intervention changes the auxiliary loss."""

    def __init__(self,arm="precedence"):
        super().__init__(arm)
        self.precedence_left=nn.Linear(2*WIDTH,WIDTH)
        self.precedence_right=nn.Linear(2*WIDTH,WIDTH)
        self.temporal_rank=nn.Linear(1,2*WIDTH,bias=False)

    def precedence(self,candidates,num_mask):
        """Positive [i,j] logits mean i before j; padding contributes zero."""
        left=self.precedence_left(candidates)
        right=self.precedence_right(candidates)
        directed=torch.bmm(left,right.transpose(1,2))/(WIDTH**.5)
        scores=directed-directed.transpose(1,2)
        n=candidates.shape[1]
        pairs=(num_mask[:,None,:]&num_mask[:,:,None])&~torch.eye(
            n,dtype=torch.bool,device=candidates.device)[None]
        scores=scores.masked_fill(~pairs,0.)
        # Expected fraction of other events that precede the candidate,
        # centered at 0. Equal evidence and isolated candidates give 0.
        rank=((scores.transpose(1,2).sigmoid()-.5)*pairs).sum(-1)/pairs.sum(-1).clamp_min(1)
        return scores,rank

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
             "precedence_logits":precedence,"temporal_ranks":rank}
        for j in range(count):
            step=self.step_embedding.weight[j].expand(batch,-1)
            x=torch.cat((self.prev_value(prev),step),-1)
            state=self.cell(x,state)
            scores=(keys*self.step_query(state)[:,None,:]).sum(-1)/(WIDTH**.5)
            scores=scores.masked_fill(~num_mask,-1e9)
            prev=_soft(scores,candidates,num_mask)
            out[POINTERS[j+1]]=scores
            out[OPERATORS[j]]=self.operator(torch.cat((state,prev),-1))
        if dynamic:
            out.update(runtime_steps=count,predicted_depth=count)
        return out


TemporalPrecedenceModel=Model

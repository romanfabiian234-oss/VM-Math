"""Learned temporal anchor attention feeding actual dynamic plan depth."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from neural_gsm8k_two_step_planner import WIDTH
from neural_mixed_depth_story_v30 import (
    DEPTHS, Model as _MixedDepth, choose_at_depth, choose_dynamic, collate,
    loss_parts, targets, training_loss,
)
from neural_three_step_story_recurrent import OPERATORS,POINTERS,_soft


def anchor_targets(plans,num_counts=None):
    """Offline-only supervision: last included event's physical number source."""
    pack=targets(plans,num_counts)
    return torch.where(pack["depth"]==0,pack["operand2"],pack["operand3"])


class Model(_MixedDepth):
    """Same topology for supervised vs detached auxiliary anchor loss."""

    def __init__(self,arm="anchor"):
        super().__init__("carry")
        self.experiment_arm=arm
        self.anchor_query=nn.Linear(2*WIDTH,WIDTH)
        self.anchor_key=nn.Linear(2*WIDTH,WIDTH)
        self.depth=nn.Linear(6*WIDTH,len(DEPTHS))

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
        candidates=z.gather(1,num_pos[...,None].expand(-1,-1,2*WIDTH))
        anchor=(self.anchor_key(candidates)*self.anchor_query(qa)[:,None,:]).sum(-1)/(WIDTH**.5)
        anchor=anchor.masked_fill(~num_mask,-1e9)
        attended=_soft(anchor,candidates,num_mask)
        d=self.depth(torch.cat((pooled,attended),-1))
        if dynamic:
            if not torch.isfinite(d).all():
                raise ValueError("nonfinite learned depth logits")
            step_count=DEPTHS[int(d[0].argmax())]
        else:
            step_count=3
        ptr=self.init_ptr(torch.cat((candidates,qa[:,None,:].expand_as(candidates)),-1)).squeeze(-1)
        ptr=ptr.masked_fill(~num_mask,-1e9)
        state=self.init_state(pooled).tanh()
        prev=_soft(ptr,candidates,num_mask)
        keys=self.numeric_keys(candidates)
        out={"initial":ptr,"depth_logits":d,"anchor_logits":anchor}
        for j in range(step_count):
            step=self.step_embedding.weight[j].expand(batch,-1)
            inputs=torch.cat((self.prev_value(prev),step),-1)
            state=self.cell(inputs,state)
            scores=(keys*self.step_query(state)[:,None,:]).sum(-1)/(WIDTH**.5)
            scores=scores.masked_fill(~num_mask,-1e9)
            prev=_soft(scores,candidates,num_mask)
            out[POINTERS[j+1]]=scores
            out[OPERATORS[j]]=self.operator(torch.cat((state,prev),-1))
        if dynamic:
            out.update(runtime_steps=step_count,predicted_depth=step_count)
        return out


TemporalAnchorDepthModel=Model

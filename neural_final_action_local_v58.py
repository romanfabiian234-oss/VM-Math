"""Matched local-vs-global candidate lexical readout for the oracle-prefix probe."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from neural_transfer_story import tokenize
from train_neural_final_action_probe_v55 import (
    Model as _Base, OPS, WIDTH, action_loss, collate as _collate, training_records,
)

ARMS={"local":"local","global":"global","active":"local","detached":"global"}
LOCAL_RADIUS=4
LEXICAL_WEIGHT=.5


def collate(records,*,arm="full",supervised=False):
    """Raw punctuation-derived segments; no chronology or source annotations."""
    records=list(records)
    batch,gold=_collate(records,arm="full" if arm in ARMS else arm,supervised=supervised)
    sentence=torch.full_like(batch["words"],-1)
    for j,record in enumerate(records):
        _,_,g,_,_=tokenize(record["prompt"])
        sentence[j,:len(g)]=torch.tensor(g,dtype=torch.long)
    return {**batch,"sentence_ids":sentence},gold


def lexical_candidate_mask(num_pos,num_mask,lexical,sentence_ids,arm="local"):
    """Boolean [batch,physical candidate,token] mask for the added readout."""
    mode=ARMS.get(arm)
    if mode is None:
        raise ValueError("arm must be local or global")
    t=lexical.shape[1]
    coord=torch.arange(t,device=lexical.device)
    numeric=((num_pos[...,None]==coord)&num_mask[...,None]).any(1)
    allowed=lexical&~numeric
    candidate_sentence=sentence_ids.gather(1,num_pos)
    nearby=(num_pos[...,None]-coord).abs()<=LOCAL_RADIUS
    same=(candidate_sentence[...,None]==sentence_ids[:,None,:])&nearby
    return (same if mode=="local" else torch.ones_like(same))&allowed[:,None,:]&num_mask[...,None]


class _Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(WIDTH,2*WIDTH,bias=False)

    def forward(self,token,num_pos,num_mask,lexical,sentence,arm):
        b,t,_=token.shape
        if (num_pos.ndim!=2 or num_pos.shape!=num_mask.shape or len(num_pos)!=b
                or num_mask.dtype!=torch.bool or lexical.shape!=(b,t)
                or lexical.dtype!=torch.bool or sentence.shape!=(b,t) or sentence.dtype!=torch.long
                or arm not in ("local","global")):
            raise ValueError("invalid candidate-local lexical lattice")
        scope=lexical_candidate_mask(num_pos,num_mask,lexical,sentence,arm)
        weight=scope.to(token.dtype)
        summary=torch.bmm(weight,token)/weight.sum(-1,keepdim=True).clamp_min(1)
        return self.project(summary).tanh()*num_mask[...,None]


class Model(_Base):
    """V57 V55-derived GRU/heads, plus one active lexical projection in both arms."""

    def __init__(self,arm="local",*,lexical_weight=LEXICAL_WEIGHT):
        if arm not in ARMS:
            raise ValueError("arm must be local or global")
        if type(lexical_weight) not in (int,float) or lexical_weight not in (0.,LEXICAL_WEIGHT):
            raise ValueError("lexical branch weight fixed .5 or diagnostic zero")
        super().__init__()
        self.arm=ARMS[arm]
        self.lexical_weight=float(lexical_weight)
        self.local_readout=_Readout()

    def forward(self,words,parts,mask,question,num_pos,num_mask,prefix,values,lexical,sentence_ids):
        b,n,k=parts.shape
        sub=F.embedding_bag(parts.reshape(b*n,k),self.char.weight,
                            mode="mean",padding_idx=0).reshape(b,n,WIDTH)
        token=(self.word(words)+sub)*lexical[...,None]
        residual=self.local_readout(token,num_pos,num_mask,lexical&mask,sentence_ids,self.arm)
        numeric=self._numeric(values)*num_mask[...,None]
        place=num_pos[...,None].expand(-1,-1,WIDTH)
        token=torch.scatter_add(token,1,place,numeric)
        packed=nn.utils.rnn.pack_padded_sequence(token,mask.sum(-1).cpu(),batch_first=True,enforce_sorted=False)
        enc,_=self.encoder(packed)
        z,_=nn.utils.rnn.pad_packed_sequence(enc,batch_first=True,total_length=n)
        doc=(z*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        q=(z*question[...,None]).sum(1)/question.sum(1,keepdim=True).clamp_min(1)
        candidates=z.gather(1,num_pos[...,None].expand(-1,-1,2*WIDTH))
        candidates=candidates+self.lexical_weight*residual
        known=self._numeric(prefix)
        features=torch.cat((candidates,numeric,q[:,None].expand_as(candidates),
                            known[:,None].expand_as(numeric)),-1)
        raw=self.pointer(features).squeeze(-1).masked_fill(~num_mask,-1e9)
        p=raw.softmax(-1).masked_fill(~num_mask,0.)
        context=(candidates*p[...,None]).sum(1)
        logits=self.action(torch.cat((doc,q,context,known),-1))
        return dict(pointer_logits=raw,operation_logits=logits[:,:3],prefix_side_logits=logits[:,3:])


@torch.inference_mode()
def score_row(model,row,*,arm="full"):
    batch,_=collate([row],arm=arm)
    out=model(**batch)
    ptr,op,side=[int(out[k][0].argmax()) for k in ("pointer_logits","operation_logits","prefix_side_logits")]
    return dict(final_number_index=ptr,operation=OPS[op],prefix_is_left=bool(side),
                oracle_prefix_diagnostic=True,scores={k:v[0].tolist() for k,v in out.items()})

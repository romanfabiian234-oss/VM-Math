"""Scratch candidate event roles for the oracle-prefix final-action probe."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from neural_final_action_local_v58 import (
    Model as _V58, OPS, WIDTH, action_loss, collate, lexical_candidate_mask, training_records,
)

ROLE_NAMES=("accepted","rejected","planned")
ROLE_ID={role:i for i,role in enumerate(ROLE_NAMES)}


def event_role_targets(rows,num_mask):
    """Training-only physical-role references. Unknown/unlabeled stay -1."""
    if not isinstance(num_mask,torch.Tensor) or num_mask.ndim!=2 or num_mask.dtype!=torch.bool:
        raise ValueError("expected physical numeral mask")
    b,n=num_mask.shape
    rows=list(rows)
    if len(rows)!=b:raise ValueError("role rows do not match model batch")
    labels=torch.full((b,n),-1,dtype=torch.long,device=num_mask.device)
    for i,r in enumerate(rows):
        if isinstance(r,dict):
            physical=r if all(type(k) is int or (isinstance(k,str) and k.isascii() and k.isdecimal()) for k in r) else None
            r=next((r[k] for k in ("event_roles","role_labels","candidate_roles","candidate_role_labels","roles") if k in r),physical)
        if r is None:continue
        if isinstance(r,dict):
            items=r.items()
        elif isinstance(r,(tuple,list)):
            if len(r)>n:raise ValueError("role row wider than candidates")
            items=enumerate(r)
        else:
            raise ValueError("expected physical role labels")
        for p,raw in items:
            if isinstance(p,str) and p.isascii() and p.isdecimal():p=int(p)
            if raw is None or raw in (-1,"unknown","unlabeled"):continue
            if type(p) is not int or not 0<=p<n or not bool(num_mask[i,p]):
                raise ValueError("role label points outside physical numeral candidates")
            if isinstance(raw,str):raw=ROLE_ID.get(raw)
            if type(raw) is not int or not 0<=raw<len(ROLE_NAMES):
                raise ValueError("unknown candidate decision role")
            labels[i,p]=raw
    return labels


def event_role_loss(logits_or_output,targets,*,num_mask=None,arm="active"):
    """Ordinary labeled role CE with a matched numeric detached control."""
    z=(logits_or_output["event_role_logits"] if isinstance(logits_or_output,dict) else logits_or_output)
    if (not isinstance(z,torch.Tensor) or z.ndim!=3 or z.shape[-1]!=len(ROLE_NAMES)
            or targets.shape!=z.shape[:2] or targets.dtype!=torch.long
            or arm not in ("active","detached")):
        raise ValueError("invalid event-role objective shape")
    y=targets.to(z.device)
    mask=y!=-1
    if num_mask is not None:
        if num_mask.shape!=y.shape or num_mask.dtype!=torch.bool:
            raise ValueError("invalid physical numeral mask")
        if (mask&~num_mask.to(z.device)).any():raise ValueError("labeled padded candidate")
    empty=z.reshape(-1)[:0].sum()
    if not mask.any():
        return empty,dict(labeled_candidates=0,exact=0,role_loss=0.,class_counts=[0,0,0])
    x=z[mask];t=y[mask]
    if not ((0<=t)&(t<len(ROLE_NAMES))).all() or not torch.isfinite(x).all():
        raise ValueError("nonfinite role data or invalid role class")
    raw=F.cross_entropy(x,t)
    result=raw if arm=="active" else raw.detach()+empty
    return result,dict(labeled_candidates=len(t),exact=int((x.argmax(-1)==t).sum()),
                       role_loss=float(raw.detach()),class_counts=t.bincount(minlength=len(ROLE_NAMES)).tolist())


class Model(_V58):
    """One topology, no gold input; only auxiliary role gradient differs."""

    def __init__(self,arm="active",*,role_weight=1.):
        if (arm not in ("active","detached") or type(role_weight) not in (float,int)
                or not math.isfinite(role_weight) or role_weight not in (0.,1.)):
            raise ValueError("expected active/detached arm and default or neutral role weight")
        super().__init__("local")
        self.experiment_arm=arm
        self.role_weight=float(role_weight)
        self.event_role=nn.Sequential(nn.Linear(4*WIDTH,WIDTH),nn.Tanh(),nn.Linear(WIDTH,len(ROLE_NAMES)))
        self.role_to_pointer=nn.Linear(len(ROLE_NAMES),1,bias=False)
        nn.init.zeros_(self.role_to_pointer.weight)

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
        role=self.event_role(torch.cat((candidates,q[:,None].expand_as(candidates)),-1))
        role_signal=self.role_to_pointer(role.softmax(-1)).squeeze(-1)
        raw=(self.pointer(features).squeeze(-1)+self.role_weight*role_signal).masked_fill(~num_mask,-1e9)
        p=raw.softmax(-1).masked_fill(~num_mask,0.)
        context=(candidates*p[...,None]).sum(1)
        logits=self.action(torch.cat((doc,q,context,known),-1))
        return dict(pointer_logits=raw,operation_logits=logits[:,:3],prefix_side_logits=logits[:,3:],
                    event_role_logits=role.masked_fill(~num_mask[...,None],-1e9))


@torch.inference_mode()
def score_row(model,row,*,arm="full"):
    x,_=collate([row],arm="full" if arm in ("active","detached") else arm)
    z=model(**x)
    ptr,op,side=[int(z[k][0].argmax()) for k in ("pointer_logits","operation_logits","prefix_side_logits")]
    return dict(final_number_index=ptr,operation=OPS[op],prefix_is_left=bool(side),
                oracle_prefix_diagnostic=True,scores={k:v[0].tolist() for k,v in z.items()})

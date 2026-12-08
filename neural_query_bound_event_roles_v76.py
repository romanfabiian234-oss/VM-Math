"""Learned query-goal to candidate-event role binding for final actions."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from neural_event_decision_roles_v73 import (
    Model as _V73, OPS,ROLE_ID,ROLE_NAMES,WIDTH,action_loss,collate,event_role_loss,
    event_role_targets,lexical_candidate_mask,training_records,
)

ARMS={"active":"question","detached":"document","question":"question","document":"document"}


def goal_role_targets(rows):
    """Training-only query goal role; absent supervision remains -1."""
    gold=[]
    for r in rows:
        if isinstance(r,dict):
            r=next((r[k] for k in ("goal_role","goal_role_id","query_role","target_role") if k in r),None)
        if r is None or r in (-1,"unknown","unlabeled"):
            gold.append(-1);continue
        if isinstance(r,str):r=ROLE_ID.get(r)
        if type(r) is not int or not 0<=r<len(ROLE_NAMES):
            raise ValueError("unknown query goal role")
        gold.append(r)
    return torch.tensor(gold,dtype=torch.long)


def goal_role_loss(logits_or_output,y):
    """Matched ordinary goal class CE, no labels consumed at inference."""
    z=logits_or_output["goal_role_logits"] if isinstance(logits_or_output,dict) else logits_or_output
    if not isinstance(z,torch.Tensor) or z.ndim!=2 or z.shape!=(len(y),len(ROLE_NAMES)) or y.dtype!=torch.long or y.ndim!=1:
        raise ValueError("bad query goal role shapes")
    y=y.to(z.device);keep=y!=-1
    if not keep.any():
        return z.reshape(-1)[:0].sum(),dict(labeled_rows=0,exact=0,goal_loss=0.,class_counts=[0,0,0])
    a,t=z[keep],y[keep]
    if not ((0<=t)&(t<len(ROLE_NAMES))).all() or not torch.isfinite(a).all():
        raise ValueError("invalid supervised goal values")
    loss=F.cross_entropy(a,t)
    return loss,dict(labeled_rows=len(t),exact=int((a.argmax(-1)==t).sum()),
                     goal_loss=float(loss.detach()),class_counts=t.bincount(minlength=len(ROLE_NAMES)).tolist())


class Model(_V73):
    """Same scratch pipeline. Only pooled input to the shared goal head differs."""

    def __init__(self,arm="active",*,bound_weight=1.):
        if arm not in ARMS or type(bound_weight) not in (int,float) or bound_weight not in (0.,1.):
            raise ValueError("invalid matched goal-binding arm or zero diagnostic")
        super().__init__("active")
        self.goal_arm=ARMS[arm]
        self.bound_weight=float(bound_weight)
        self.goal_role=nn.Sequential(nn.Linear(2*WIDTH,WIDTH),nn.Tanh(),nn.Linear(WIDTH,len(ROLE_NAMES)))
        self.role_binding=nn.Linear(len(ROLE_NAMES),1,bias=False)
        nn.init.zeros_(self.role_binding.weight)

    def binding_correction(self,candidate,goal,num_mask):
        """Coordinatewise learned overlap of two inferred role distributions."""
        if (candidate.ndim!=3 or candidate.shape[-1]!=len(ROLE_NAMES)
                or goal.shape!=(len(candidate),len(ROLE_NAMES))
                or num_mask.shape!=candidate.shape[:2] or num_mask.dtype!=torch.bool):
            raise ValueError("incompatible role binding shapes")
        match=candidate*goal[:,None,:]
        return self.role_binding(match).squeeze(-1).masked_fill(~num_mask,0.)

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
        goal=self.goal_role(q if self.goal_arm=="question" else doc)
        posterior=role.softmax(-1)
        role_signal=self.role_to_pointer(posterior).squeeze(-1)
        match=self.binding_correction(posterior,goal.softmax(-1),num_mask)
        raw=(self.pointer(features).squeeze(-1)+self.role_weight*role_signal+
             self.bound_weight*match).masked_fill(~num_mask,-1e9)
        p=raw.softmax(-1).masked_fill(~num_mask,0.)
        context=(candidates*p[...,None]).sum(1)
        logits=self.action(torch.cat((doc,q,context,known),-1))
        return dict(pointer_logits=raw,operation_logits=logits[:,:3],prefix_side_logits=logits[:,3:],
                    event_role_logits=role.masked_fill(~num_mask[...,None],-1e9),
                    goal_role_logits=goal)


@torch.inference_mode()
def score_row(model,row,*,arm="full"):
    x,_=collate([row],arm="full" if arm in ARMS else arm)
    z=model(**x)
    ptr,op,side=[int(z[k][0].argmax()) for k in ("pointer_logits","operation_logits","prefix_side_logits")]
    return dict(final_number_index=ptr,operation=OPS[op],prefix_is_left=bool(side),
                oracle_prefix_diagnostic=True,scores={k:v[0].tolist() for k,v in z.items()})

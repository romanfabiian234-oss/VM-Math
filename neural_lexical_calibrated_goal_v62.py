"""Learned, not rule-based, calibration from public query/candidate overlap."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from neural_final_action_local_v58 import (
    Model as _Local, OPS, WIDTH, action_loss, collate as _collate,
    lexical_candidate_mask, training_records,
)
from neural_transfer_story import tokenize

STOP=frozenset(("a an and any are as at be been by could did do does for from had has have how if in is it its many much of on or should that the their them then there they this to was were what when which who will with would").split())
TITLES=frozenset(("mr mrs ms miss mx dr prof professor sir madam dame rev st".split()))
RADIUS=4
ARMS={"active":"candidate","detached":"pooled","candidate":"candidate","pooled":"pooled"}
GATE_WIDTH=4


def overlap_features(prompt,lexical=None,question_mask=None):
    """Physical candidate overlap from public raw words; not an answer rule."""
    words,numbers,sentence,q0,_=tokenize(prompt)
    n=len(words)
    use=[True]*n if lexical is None else lexical
    q_use=[i>=q0 for i in range(n)] if question_mask is None else question_mask
    if len(use)!=n or len(q_use)!=n:
        raise ValueError("visibility masks must align with raw tokens")
    def vocab(indices):
        return {words[i] for i in indices if use[i] and words[i].isascii()
                and words[i].isalpha() and words[i] not in STOP and words[i] not in TITLES}
    q=vocab(i for i in range(n) if i>=q0 and q_use[i])
    result=[]
    for p in numbers:
        c=vocab(i for i in range(max(0,p-RADIUS),min(n,q0,p+RADIUS+1))
                if sentence[i]==sentence[p])
        common=len(c&q)
        result.append((float(common),common/max(1,len(c|q))))
    return result


def collate(records,*,arm="full",supervised=False):
    records=list(records)
    batch,gold=_collate(records,arm="full" if arm in ARMS else arm,supervised=supervised)
    f=torch.zeros((*batch["num_pos"].shape,2),dtype=torch.float32)
    for j,row in enumerate(records):
        n=int(batch["mask"][j].sum())
        x=overlap_features(row["prompt"],batch["lexical"][j,:n].tolist(),
                           batch["question"][j,:n].tolist())
        if len(x)!=int(batch["num_mask"][j].sum()):
            raise ValueError("lexical features moved physical numeral slots")
        if x:f[j,:len(x)]=torch.tensor(x)
    return {**batch,"lexical_overlap":f},gold


class Model(_Local):
    """Matched candidate calibration, exact upstream behavior at initialization."""
    def __init__(self,arm="active"):
        if arm not in ARMS:
            raise ValueError("arm must be active/candidate or detached/pooled")
        super().__init__("local")
        self.calibration_arm=ARMS[arm]
        self.overlap_projection=nn.Linear(2,GATE_WIDTH,bias=False)
        nn.init.zeros_(self.overlap_projection.weight)
        self.overlap_gate=nn.Linear(2*WIDTH,GATE_WIDTH)

    def lexical_calibration(self,overlap,candidates,num_mask):
        if overlap.shape!=(*num_mask.shape,2) or candidates.shape[:2]!=num_mask.shape:
            raise ValueError("candidate lexical feature geometry differs")
        x=overlap.to(candidates.dtype)
        if not torch.isfinite(x[num_mask]).all():
            raise ValueError("nonfinite visible lexical feature")
        x=x.masked_fill(~num_mask[...,None],0.)
        pooled=x.sum(1,keepdim=True)/num_mask.sum(1,keepdim=True)[...,None].clamp_min(1)
        feat=x if self.calibration_arm=="candidate" else pooled.expand_as(x)
        projected=self.overlap_projection(feat).tanh()
        # Even a shared lexical summary remains learnable: a candidate-local
        # contextual gate prevents its contribution being a constant logit shift.
        gate=self.overlap_gate(candidates).sigmoid()
        delta=(projected*gate).mean(-1)
        return delta.masked_fill(~num_mask,0.)

    def forward(self,words,parts,mask,question,num_pos,num_mask,prefix,values,lexical,sentence_ids,lexical_overlap):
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
        delta=self.lexical_calibration(lexical_overlap,candidates,num_mask)
        raw=(self.pointer(features).squeeze(-1)+delta).masked_fill(~num_mask,-1e9)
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

"""Grounded two-step planner with a small learned answerability gate."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from neural_gsm8k_operand_conditioned import Model as _OperandModel,collate,targets
from neural_gsm8k_two_step_planner import POINTERS, WIDTH, choose as _choose

REFUSAL_LABELS=("unsupported","supported")


class Model(_OperandModel):
    """The scientific comparator changes supervision, not topology."""
    def __init__(self,arm="grounded"):
        super().__init__("conditioned")
        self.experiment_arm=arm
        self.support=nn.Linear(4*WIDTH,2)

    def forward(self,words,parts,mask,question,num_pos,num_mask):
        # Keep every V21 conditioned operator/pointer operation and parameter.
        b,w,k=parts.shape
        sub=F.embedding_bag(parts.reshape(b*w,k),self.char.weight,
                            mode="mean",padding_idx=0).reshape(b,w,WIDTH)
        emb=self.word(words)+sub
        positions=torch.arange(w,device=words.device)
        numeric=((num_pos[...,None]==positions)&num_mask[...,None]).any(1)
        emb=torch.where(numeric[...,None],self.number,emb)
        f=torch.cat((emb,question[...,None].to(emb.dtype)),-1)
        x=nn.utils.rnn.pack_padded_sequence(f,mask.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        y,_=self.encoder(x)
        z,_=nn.utils.rnn.pad_packed_sequence(y,batch_first=True,total_length=w)
        qa=(z*question[...,None]).sum(1)/question.sum(1,keepdim=True).clamp_min(1)
        doc=(z*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        sel=z.gather(1,num_pos[...,None].expand(-1,-1,2*WIDTH))
        ptr=self.pointer(torch.cat((sel,qa[:,None,:].expand_as(sel)),-1))
        ptr=ptr.masked_fill(~num_mask[...,None],-1e9)
        attention=ptr.transpose(1,2).softmax(-1)*num_mask[:,None,:]
        attention=attention/attention.sum(-1,keepdim=True).clamp_min(1e-8)
        grounded=torch.bmm(attention,sel)
        a,b=self.ops(grounded,qa,doc)
        return {**{name:ptr[...,i] for i,name in enumerate(POINTERS)},"op1":a,"op2":b,
                "answerable":self.support(torch.cat((doc,qa),-1))}


def choose(logits,num_count=None,*,row=0,require_answerable=True):
    """Argmax refusal gate before plan decoding; no gold or arithmetic."""
    if type(row) is not int or row<0:
        raise ValueError("invalid row")
    a=logits["answerable"]
    if a.ndim==2:
        if row>=len(a):
            raise ValueError("row outside answerability batch")
        a=a[row]
    if a.shape!=(2,) or not a.is_floating_point() or not torch.isfinite(a).all():
        raise ValueError("invalid answerability logits")
    p=float(a.detach().softmax(-1)[1])
    accept=bool(int(a.argmax()))
    support={"predicted_answerable":accept,"answerable_probability":p,
             "answerability_enforced":bool(require_answerable)}
    if require_answerable and not accept:
        return {**support,"status":"refused","reason":"model_unsupported","plan":None,
                "combinations_considered":0,"combinations_scored":0}
    return {**_choose(logits,num_count=num_count,row=row),**support}


GroundedRefusalModel=Model

"""Matched numeric-feature planner: actual digits vs per-example remapping."""
from __future__ import annotations

from hashlib import sha256
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from neural_gsm8k_operand_conditioned import Model as _OperandBase
from neural_gsm8k_two_step_planner import POINTERS, WIDTH, choose, collate as _base_collate, targets
from neural_transfer_story import tokenize

MAX_DECIMAL_WIDTH=24


def digit_permutation(text):
    """Deterministic raw-text-only permutation; no label or answer input."""
    key=sha256(text.encode()).digest()
    p=list(range(10));Random(int.from_bytes(key[:16],"big")).shuffle(p)
    return tuple(p)


def collate(texts,arm="actual"):
    if arm not in ("actual","remapped"):
        raise ValueError("arm must be actual or remapped")
    texts=list(texts)
    batch=_base_collate(texts,arm="ordered")
    numbers=[]
    for text in texts:
        words,num_pos,*_=tokenize(text)
        values=[words[i] for i in num_pos]
        if any(len(v)>MAX_DECIMAL_WIDTH for v in values):
            raise ValueError("decimal token exceeds maximum supported width")
        numbers.append(values)
    d=max(1,max((len(v) for row in numbers for v in row),default=0))
    out=torch.zeros((*batch["num_pos"].shape,d),dtype=torch.long)
    for i,row in enumerate(numbers):
        p=digit_permutation(texts[i]) if arm=="remapped" else range(10)
        for j,v in enumerate(row):
            # Transform digits individually, not the number as an integer:
            # a remapped leading zero remains an observed physical digit.
            out[i,j,:len(v)]=torch.tensor([1+p[ord(c)-48] for c in v])
    return {**batch,"decimal_digits":out}


class Model(_OperandBase):
    """V21 grounded path with the same active numeric features in both arms."""
    def __init__(self,arm="actual"):
        if arm not in ("actual","remapped"):
            raise ValueError("arm must be actual or remapped")
        super().__init__("conditioned")
        self.experiment_arm=arm
        self.digit=nn.Embedding(11,WIDTH,padding_idx=0)
        self.position=nn.Embedding(MAX_DECIMAL_WIDTH,WIDTH)
        self.decimal_width=nn.Embedding(MAX_DECIMAL_WIDTH+1,WIDTH,padding_idx=0)

    def forward(self,words,parts,mask,question,num_pos,num_mask,decimal_digits):
        b,w,k=parts.shape
        if decimal_digits.ndim!=3 or decimal_digits.shape[:2]!=num_pos.shape:
            raise ValueError("decimal digits must align with original physical pointers")
        d=decimal_digits.shape[-1]
        if not 1<=d<=MAX_DECIMAL_WIDTH:
            raise ValueError("unsupported decimal embedding width")
        sub=F.embedding_bag(parts.reshape(b*w,k),self.char.weight,
                            mode="mean",padding_idx=0).reshape(b,w,WIDTH)
        emb=self.word(words)+sub
        coords=torch.arange(w,device=words.device)
        nmask=decimal_digits!=0
        length=nmask.sum(-1)
        place=torch.arange(d,device=words.device)
        # Positional multipliers, not additive mean embeddings: changing
        # digit order changes their learned interactions.
        dig=self.digit(decimal_digits)*(1.+self.position(place))
        dec=(dig*nmask[...,None]).sum(-2)/length[...,None].clamp_min(1)
        dec=(dec+self.decimal_width(length))*num_mask[...,None]
        avail=((num_pos[...,None]==coords)&num_mask[...,None]).any(1)
        source=emb.new_zeros(emb.shape).scatter_add(1,num_pos[...,None].expand_as(dec),dec)
        emb=torch.where(avail[...,None],self.number+source,emb)
        f=torch.cat((emb,question[...,None].to(emb.dtype)),-1)
        p=nn.utils.rnn.pack_padded_sequence(f,mask.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        p,_=self.encoder(p)
        z,_=nn.utils.rnn.pad_packed_sequence(p,batch_first=True,total_length=w)
        qa=(z*question[...,None]).sum(1)/question.sum(1,keepdim=True).clamp_min(1)
        doc=(z*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        sel=z.gather(1,num_pos[...,None].expand(-1,-1,2*WIDTH))
        ptr=self.pointer(torch.cat((sel,qa[:,None,:].expand_as(sel)),-1)).masked_fill(
            ~num_mask[...,None],-1e9)
        attention=ptr.transpose(1,2).softmax(-1)*num_mask[:,None,:]
        attention=attention/attention.sum(-1,keepdim=True).clamp_min(1e-8)
        grounded=torch.bmm(attention,sel)
        a,b=self.ops(grounded,qa,doc)
        return {**{name:ptr[...,i] for i,name in enumerate(POINTERS)},"op1":a,"op2":b}


ValueGroundedModel=Model

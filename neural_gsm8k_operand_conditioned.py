"""Matched learned two-step operator decoding, with or without soft operands."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from neural_gsm8k_two_step_planner import (
    Model as _GlobalBase, OPS, POINTERS, WIDTH, choose, collate, targets,
)


class OperatorHead(nn.Module):
    """Shared step decoder. The two semantic input projections are independent."""
    def __init__(self):
        super().__init__()
        d=2*WIDTH
        self.earlier=nn.Linear(d,WIDTH)
        self.incoming=nn.Linear(d,WIDTH)
        self.question=nn.Linear(d,WIDTH)
        self.context=nn.Linear(d,WIDTH)
        self.cell=nn.GRUCell(WIDTH,WIDTH)
        self.readout=nn.Linear(WIDTH,len(OPS))

    def forward(self,keys,question,document):
        left=self.earlier(keys[:,:2])
        right=self.incoming(keys[:,1:])
        q=self.question(question)
        state=self.context(document).tanh()
        # Step2 reads the hidden state produced by step1. No intermediate
        # operands, gold operators, values, or solved answer are supplied.
        z=(left+right+q[:,None,:]).tanh()
        op1=self.cell(z[:,0],state)
        op2=self.cell(z[:,1],op1)
        return self.readout(op1),self.readout(op2)


class Model(_GlobalBase):
    """Preserve common encoder/pointers; change operator grounding only."""
    def __init__(self,arm="conditioned"):
        if arm not in ("conditioned","global"):
            raise ValueError("arm must be conditioned or global")
        super().__init__("ordered")
        self.arm=arm
        self.ops=OperatorHead()

    def forward(self,words,parts,mask,question,num_pos,num_mask):
        b,w,k=parts.shape
        sub=F.embedding_bag(parts.reshape(b*w,k),self.char.weight,
                            mode="mean",padding_idx=0).reshape(b,w,WIDTH)
        emb=self.word(words)+sub
        positions=torch.arange(w,device=words.device)
        numeric=((num_pos[...,None]==positions)&num_mask[...,None]).any(1)
        emb=torch.where(numeric[...,None],self.number,emb)
        f=torch.cat((emb,question[...,None].to(emb.dtype)),-1)
        x=nn.utils.rnn.pack_padded_sequence(f,mask.sum(1).cpu(),
                                            batch_first=True,enforce_sorted=False)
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
        pooled=doc[:,None,:].expand_as(grounded)
        keys=grounded if self.arm=="conditioned" else pooled
        op1,op2=self.ops(keys,qa,doc)
        return {**{name:ptr[...,i] for i,name in enumerate(POINTERS)},"op1":op1,"op2":op2}


OperandConditionedModel=Model

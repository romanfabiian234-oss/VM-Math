"""Matched lightweight answerability prediction with question-linked scope."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from neural_transfer_story_subword import collate as _subword_collate

VOCAB = 2048
WIDTH = 16


def collate(texts):
    """One shared random lexical/character basis, no answerability labels."""
    return _subword_collate(texts,arm="shared")


def _compress(ids):
    return torch.where(ids==0,0,(ids-1)%(VOCAB-1)+1)


def _mean(weights,values):
    return (weights[...,None]*values).sum(-2)/weights.sum(-1,keepdim=True).clamp_min(1)


class Model(nn.Module):
    """Scope changes where question-matching lexical evidence is summarized.

    Both arms read same raw question, all story clauses, their token and
    character-piece vectors, and the exact token-equality relation. The pooled
    arm gets a single joint entity bag for all clauses; only treatment gets
    clause-indexed matching evidence. Both use the same learned attention.
    """
    def __init__(self,arm="scoped"):
        super().__init__()
        if arm not in ("scoped","pooled"):
            raise ValueError("arm must be scoped or pooled")
        self.arm=arm
        self.word=nn.Embedding(VOCAB,WIDTH,padding_idx=0)
        self.char=nn.Embedding(VOCAB,WIDTH,padding_idx=0)
        self.number=nn.Parameter(torch.zeros(WIDTH))
        self.token=nn.Linear(WIDTH,WIDTH)
        self.clause_key=nn.Linear(2*WIDTH+1,WIDTH)
        self.clause_value=nn.Linear(2*WIDTH+1,WIDTH)
        self.query=nn.Linear(WIDTH,WIDTH)
        self.readout=nn.Sequential(nn.Linear(3*WIDTH,WIDTH),nn.Tanh(),nn.Linear(WIDTH,2))

    def forward(self,tokens,token_mask,num_pos,num_mask,segment,question_mask,question_equal,subwords):
        b,w,k=subwords.shape
        chars=F.embedding_bag(_compress(subwords).reshape(b*w,k),self.char.weight,
                              mode="mean",padding_idx=0).reshape(b,w,WIDTH)
        token=self.word(_compress(tokens))+chars
        coords=torch.arange(w,device=tokens.device)
        numeric=((num_pos[...,None]==coords)&num_mask[...,None]).any(dim=1)
        value=self.token(torch.where(numeric[...,None],self.number,token)).tanh()
        q=question_mask&token_mask
        story=~q&token_mask

        # Clause candidate slots are raw punctuation groups. Bag them without
        # learned semantics, independent of labels and listed actor values.
        group=(segment[:,None,:]==coords[None,:,None])&story[:,None,:]
        group=group.to(value.dtype)
        cnt=group.sum(-1,keepdim=True)
        clause=torch.bmm(group,value)/cnt.clamp_min(1)
        mask=cnt[...,0]>0
        eq=question_equal.to(value.dtype)*story
        if self.arm=="scoped":
            g1=group*eq[:,None,:]
            total=g1.sum(-1,keepdim=True)
            match=torch.bmm(g1,value)/total.clamp_min(1)
            fraction=total/cnt.clamp_min(1)
        else:
            # Keep the same raw equality features, but discard their
            # attachment to any individual story clause.
            match=_mean(eq,value)[:,None,:].expand_as(clause)
            fraction=(eq.sum(-1)/story.sum(-1).clamp_min(1))[:,None,None].expand(b,w,1)
        features=torch.cat((clause,match,fraction),dim=-1)
        question=_mean(q.to(value.dtype),value)
        query=self.query(question)
        key=self.clause_key(features).tanh()
        logits=(key*query[:,None,:]).sum(-1)/(WIDTH**.5)
        attention=logits.masked_fill(~mask,-1e9).softmax(-1)*mask
        context=(attention[...,None]*self.clause_value(features).tanh()).sum(1)
        global_read=_mean(story.to(value.dtype),value)
        return {"answerable":self.readout(torch.cat((context,global_read,question),-1))}


TransferScopeModel=Model

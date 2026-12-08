"""Neural participant frames coupled to signed arithmetic source roles."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from neural_transfer_story import WIDTH, tokenize
from neural_transfer_story_local_roles import NUM_ROLES, choose
from neural_transfer_story_subword import Model as _Subword, collate as _subword_collate


def collate(texts):
    """Token IDs, character pieces and exact generic lexical equality only."""
    texts=list(texts)
    batch=_subword_collate(texts,arm="shared")
    b,w=batch["tokens"].shape
    mask=torch.zeros((b,w),dtype=torch.bool)
    tokgroups=torch.full((b,w),-1,dtype=torch.long)
    for i,text in enumerate(texts):
        tokens,_nums,_segments,q0,_ids=tokenize(text)
        vocab={}
        for j,t in enumerate(tokens):
            if j<q0 and any(c.isalpha() for c in t):
                mask[i,j]=True
                tokgroups[i,j]=vocab.setdefault(t,len(vocab))
    same=(tokgroups[...,None]==tokgroups[:,None,:])&mask[...,None]&mask[:,None,:]
    return {**batch,"actor_mask":mask,"actor_same":same}


def _prob(scores,mask):
    prob=scores.masked_fill(~mask,-1e9).softmax(-1)*mask
    return prob/prob.sum(-1,keepdim=True).clamp_min(1e-8)


class Model(_Subword):
    """One identical participant-frame model for both loss ablations."""
    def __init__(self,arm="frames"):
        super().__init__("shared")
        self.experiment_arm=arm  # Descriptive only; model topology is always the same.
        d=2*WIDTH
        self.q_proj=nn.Linear(d,d,bias=False)
        self.q_key=nn.Linear(d,d,bias=False)
        self.q_equal=nn.Parameter(torch.zeros(()))
        self.src_query=nn.Linear(d,d,bias=False)
        self.src_key=nn.Linear(d,d,bias=False)
        self.src_bias=nn.Linear(d,1)
        self.dst_query=nn.Linear(d,d,bias=False)
        self.dst_key=nn.Linear(d,d,bias=False)
        self.dst_bias=nn.Linear(d,1)
        self.roles=nn.Sequential(nn.Linear(3*WIDTH+2*d+3,WIDTH),nn.Tanh(),
                                 nn.Linear(WIDTH,NUM_ROLES))

    def forward(self,tokens,token_mask,num_pos,num_mask,segment,question_mask,question_equal,
                subwords,actor_mask,actor_same):
        b,w,k=subwords.shape
        emb=self.embedding(tokens)
        chars=F.embedding_bag(subwords.reshape(b*w,k),self.char_embedding.weight,
                              mode="mean",padding_idx=0).reshape(b,w,WIDTH)
        ix=torch.arange(w,device=tokens.device)
        numeric=((num_pos[...,None]==ix)&num_mask[...,None]).any(1)
        emb=torch.where(numeric[...,None],self.number_embedding,emb+chars)
        qweight=question_mask.to(emb.dtype)
        question=(emb*qweight[...,None]).sum(1)/qweight.sum(1,keepdim=True).clamp_min(1)
        same=(segment[...,None]==segment[:,None,:])&token_mask[:,None,:]
        weights=same.to(emb.dtype)
        clause=torch.bmm(weights,emb)/weights.sum(-1,keepdim=True).clamp_min(1)
        features=torch.cat((emb,clause,question[:,None,:].expand_as(emb),
                            question_equal[...,None].to(emb.dtype),qweight[...,None]),-1)
        h=self.compose(features).tanh()
        p=nn.utils.rnn.pack_padded_sequence(h,token_mask.sum(1).cpu(),
                                            batch_first=True,enforce_sorted=False)
        p,_=self.encoder(p)
        latent,_=nn.utils.rnn.pad_packed_sequence(p,batch_first=True,total_length=w)
        summary=(latent*token_mask[...,None]).sum(1)/token_mask.sum(1,keepdim=True).clamp_min(1)
        qctx=(latent*qweight[...,None]).sum(1)/qweight.sum(1,keepdim=True).clamp_min(1)
        qlogit=(self.q_key(latent)*self.q_proj(qctx)[:,None,:]).sum(-1)/(2*WIDTH)**.5
        qlogit=qlogit+self.q_equal*question_equal.to(qlogit.dtype)
        qal=_prob(qlogit,actor_mask)
        # Distribute query-actor mass to all exactly equal raw terms. This
        # routes reference evidence but does not interpret actor/action semantics.
        aliases=torch.bmm(actor_same.to(latent.dtype),qal[...,None]).squeeze(-1)
        local=latent.gather(1,num_pos[...,None].expand(-1,-1,2*WIDTH))
        local_clause=clause.gather(1,num_pos[...,None].expand(-1,-1,WIDTH))
        src=torch.bmm(self.src_query(local),self.src_key(latent).transpose(1,2))/(2*WIDTH)**.5
        dst=torch.bmm(self.dst_query(local),self.dst_key(latent).transpose(1,2))/(2*WIDTH)**.5
        src=src+self.src_bias(latent).transpose(1,2);dst=dst+self.dst_bias(latent).transpose(1,2)
        mask=actor_mask[:,None,:]&num_mask[...,None]
        ps,pd=_prob(src,mask),_prob(dst,mask)
        sc,tc=torch.bmm(ps,latent),torch.bmm(pd,latent)
        sa,ta=(ps*aliases[:,None,:]).sum(-1,keepdim=True),(pd*aliases[:,None,:]).sum(-1,keepdim=True)
        roles=self.roles(torch.cat((local,local_clause,sc,tc,sa,ta,ta-sa),-1))
        return {"role_logits":roles.masked_fill(~num_mask[...,None],-1e9),
                "answerable":self.support(summary),
                "query_logits":qlogit.masked_fill(~actor_mask,-1e9),
                "source_logits":src.masked_fill(~mask,-1e9),
                "target_logits":dst.masked_fill(~mask,-1e9)}


TransferFrameModel=Model

"""Matched character morphology intervention, with anonymized numeric values."""
from __future__ import annotations

import zlib

import torch
from torch import nn
from torch.nn import functional as F

from neural_transfer_story import WIDTH, collate as _base_collate, tokenize
from neural_transfer_story_local_roles import Model as _RoleModel, choose

SUBWORD_VOCAB = 4096
MAX_GRAMS_PER_TOKEN = 40


def _validate_arm(arm):
    if arm not in ("shared","scrambled"):
        raise ValueError("arm must be shared or scrambled")


def pieces(token):
    """Exact same pieces for both arms, lexical identifiers only."""
    if not any(c.isalpha() for c in token):
        return ()
    wrapped = "^" + token + "$"
    return tuple(wrapped[j:j+n] for n in (3,4,5)
                 for j in range(len(wrapped)-n+1))[:MAX_GRAMS_PER_TOKEN]


def piece_ids(token, arm="shared"):
    _validate_arm(arm)
    grams=pieces(token)
    salt="" if arm=="shared" else token+"\x1f"
    return tuple(1+zlib.crc32((salt+p).encode())%(SUBWORD_VOCAB-1) for p in grams)


def collate(texts,arm="shared"):
    """Add padded character-piece IDs without any label or numeric values."""
    _validate_arm(arm)
    texts=list(texts)
    batch=_base_collate(texts)
    encoded=[[piece_ids(t,arm) for t in tokenize(x)[0]] for x in texts]
    k=max(1,max(len(p) for ts in encoded for p in ts))
    codes=torch.zeros((*batch["tokens"].shape,k),dtype=torch.long)
    for i,ts in enumerate(encoded):
        for j,p in enumerate(ts):
            if p:
                codes[i,j,:len(p)]=torch.tensor(p)
    return {**batch,"subwords":codes}


class Model(_RoleModel):
    """Both algorithms use exactly the same learned word/character tensors."""
    def __init__(self,arm="shared"):
        _validate_arm(arm)
        super().__init__(arm)
        self.char_embedding=nn.Embedding(SUBWORD_VOCAB,WIDTH,padding_idx=0)

    def forward(self,tokens,token_mask,num_pos,num_mask,segment,question_mask,question_equal,subwords):
        emb=self.embedding(tokens)
        b,w,k=subwords.shape
        chars=F.embedding_bag(subwords.reshape(b*w,k),self.char_embedding.weight,
                              mode="mean",padding_idx=0).reshape(b,w,WIDTH)
        coords=torch.arange(w,device=tokens.device)
        numeric=((num_pos[...,None]==coords)&num_mask[...,None]).any(dim=1)
        emb=torch.where(numeric[...,None],self.number_embedding,emb+chars)
        qweight=question_mask.to(emb.dtype)
        question=(emb*qweight[...,None]).sum(1)/qweight.sum(1,keepdim=True).clamp_min(1)
        same=(segment[...,None]==segment[:,None,:])&token_mask[:,None,:]
        sw=same.to(emb.dtype)
        clause=torch.bmm(sw,emb)/sw.sum(-1,keepdim=True).clamp_min(1)
        features=torch.cat((emb,clause,question[:,None,:].expand_as(emb),
                            question_equal[...,None].to(emb.dtype),qweight[...,None]),-1)
        hidden=self.compose(features).tanh()
        pack=nn.utils.rnn.pack_padded_sequence(hidden,token_mask.sum(1).cpu(),
                                               batch_first=True,enforce_sorted=False)
        encoded,_=self.encoder(pack)
        latent,_=nn.utils.rnn.pad_packed_sequence(encoded,batch_first=True,total_length=w)
        summary=(latent*token_mask[...,None]).sum(1)/token_mask.sum(1,keepdim=True).clamp_min(1)
        local=latent.gather(1,num_pos[...,None].expand(-1,-1,2*WIDTH))
        local_clause=clause.gather(1,num_pos[...,None].expand(-1,-1,WIDTH))
        roles=self.roles(torch.cat((local,local_clause),-1))
        roles=roles.masked_fill(~num_mask[...,None],-1e9)
        return dict(role_logits=roles,answerable=self.support(summary))


TransferSubwordModel=Model

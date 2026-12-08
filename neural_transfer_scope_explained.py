"""Explanatory abstention with learned story issue and actor binding heads."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from neural_transfer_frames_syntax_warmup import _encode
from neural_transfer_story import WIDTH
from neural_transfer_story_frames import _prob, collate
from neural_transfer_story_subword import Model as _Backbone

ISSUES=("missing_opening","missing_amount","missing_direction","conflicting_count")
MODES=("supported",*ISSUES)


class Model(_Backbone):
    """Identical explained/free model; external training changes loss only."""

    def __init__(self,arm="explained"):
        if arm not in ("explained","free"):
            raise ValueError("arm must be explained or free")
        super().__init__("shared")
        self.experiment_arm=arm
        del self.roles,self.support
        d=2*WIDTH
        self.question_repr=nn.Linear(WIDTH,d)
        self.question_key=nn.Linear(d,d,bias=False)
        self.question_equality=nn.Parameter(torch.zeros(()))
        self.issue=nn.Sequential(nn.Linear(d,WIDTH),nn.Tanh(),nn.Linear(WIDTH,len(ISSUES)))
        self.issue_type_embeddings=nn.Parameter(torch.empty(len(ISSUES),d))
        nn.init.normal_(self.issue_type_embeddings,std=.05)
        self.affected_key=nn.Linear(d,d,bias=False)
        self.affected_query=nn.Linear(d,d)
        self.supported=nn.Linear(d+2,1)
        self.binding_scale=nn.Parameter(torch.zeros(()))

    def forward(self,**batch):
        token=batch["tokens"]; valid=batch["token_mask"]; qmask=batch["question_mask"]&valid
        story=valid&~qmask
        # Remove question completely from the issue encoder, not just attention.
        # A dummy token maintains nonempty pack lengths without affecting any
        # story-only feature on an input containing just a question.
        have_story=story.any(1)
        story_for_pack=story.clone()
        story_for_pack[:,0]|=~have_story
        zero_q=torch.zeros_like(qmask)
        story_batch={**batch,"token_mask":story_for_pack,"question_mask":zero_q,
                     "question_equal":torch.zeros_like(batch["question_equal"])}
        latent=_encode(self,story_batch)
        story_emb=(latent*story[...,None]).sum(1)/story.sum(1,keepdim=True).clamp_min(1)
        issue=self.issue(story_emb)
        issue_type=issue.softmax(-1)@self.issue_type_embeddings
        affected_query=self.affected_query(story_emb+issue_type)
        affected=(self.affected_key(latent)*affected_query[:,None,:]).sum(-1)/(2*WIDTH)**.5

        b,w,k=batch["subwords"].shape
        char=F.embedding_bag(batch["subwords"].reshape(b*w,k),self.char_embedding.weight,
                             mode="mean",padding_idx=0).reshape(b,w,WIDTH)
        emb=self.embedding(token)+char
        cols=torch.arange(w,device=token.device)
        numeric=((batch["num_pos"][...,None]==cols)&batch["num_mask"][...,None]).any(1)
        emb=torch.where(numeric[...,None],self.number_embedding,emb)
        qvec=(emb*qmask[...,None]).sum(1)/qmask.sum(1,keepdim=True).clamp_min(1)
        q=(self.question_key(latent)*self.question_repr(qvec)[:,None,:]).sum(-1)/(2*WIDTH)**.5
        q=q+self.question_equality*batch["question_equal"].to(q.dtype)
        eligible=batch["actor_mask"]&story
        qp,ap=_prob(q,eligible),_prob(affected,eligible)
        q_alias=torch.bmm(batch["actor_same"].to(q.dtype),qp[...,None]).squeeze(-1)
        bind=(q_alias*ap).sum(-1).clamp(0,1)
        adj=F.softplus(self.binding_scale)*torch.logit(bind.clamp(1e-4,1-1e-4))
        supported=self.supported(torch.cat((story_emb,bind[:,None],have_story[:,None].to(q.dtype)),-1))
        mode=torch.cat((supported,issue+adj[:,None]),-1)
        return {"mode_logits":mode,"answerable":torch.stack((mode[:,1:].logsumexp(-1),mode[:,0]),-1),
                "issue_logits":issue,"query_logits":q.masked_fill(~eligible,-1e9),
                "affected_logits":affected.masked_fill(~eligible,-1e9),
                "story_mask":eligible,"binding_probability":bind}


TransferScopeExplainedModel=Model

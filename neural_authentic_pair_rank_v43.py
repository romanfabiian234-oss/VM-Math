"""V43 learned ordered-pair compatibility with fixed joint decode correction."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from neural_authentic_pair_op_v41 import (
    DEPTHS, Model as _V41, anchor_targets, choose_at_depth, choose_dynamic, collate,
    event_operator_loss,event_operator_targets,expected_pair_logits,loss_parts,
    pair_operator_loss,precedence_loss,precedence_targets,targets,training_loss,
)
from neural_gsm8k_two_step_planner import WIDTH
from neural_three_step_story_recurrent import OPERATORS,POINTERS,_soft
from vm_authentic_joint_decode_v42 import decode as _v42_decode

PAIR_RANK_COEFFICIENT=.5


def pair_rank_loss(logits,positive_mask,eligible_mask):
    """Training-only set-marginal CE over allowed ordered pair candidates."""
    if (logits.ndim!=3 or logits.shape[1]!=logits.shape[2]
            or positive_mask.shape!=logits.shape or eligible_mask.shape!=logits.shape
            or positive_mask.dtype!=torch.bool or eligible_mask.dtype!=torch.bool):
        raise ValueError("invalid rank target tensors")
    p=positive_mask.to(logits.device)
    e=eligible_mask.to(logits.device)
    if (p&~e).any() or (e.diagonal(dim1=-2,dim2=-1)).any():
        raise ValueError("positives must be eligible distinct source pairs")
    if (e&(logits<=-1e8)).any() or not torch.isfinite(logits).all():
        raise ValueError("eligibility includes padding/masked or nonfinite logits")
    contributing=p.flatten(1).any(-1)
    if not contributing.any():
        return logits.reshape(-1)[:0].sum()
    rank=logits[contributing].flatten(1)
    pos=p[contributing].flatten(1)
    eligible=e[contributing].flatten(1)
    return (rank.masked_fill(~eligible,float("-inf")).logsumexp(-1)-
            rank.masked_fill(~pos,float("-inf")).logsumexp(-1)).mean()


@torch.inference_mode()
def decode_ranked(logits,num_count=None,*,base="pair",neutral_rank=False):
    """Score each first ordered pair once, then reuse across legal later slots."""
    if base not in ("pair","joint") or type(neutral_rank) is not bool:
        raise ValueError("rank control must be V42 pair or joint")
    result=_v42_decode(logits,num_count,mode=base)
    if neutral_rank or result["status"]!="selected":
        return result
    h=logits.get("pair_rank_logits")
    width=logits["initial"].shape[-1]
    if (not isinstance(h,torch.Tensor) or h.shape!=(1,width,width)
            or not h.is_floating_point() or not torch.isfinite(h).all()):
        raise ValueError("expected finite ordered rank logits")
    pairs={tuple(row["plan"][::2][:2]) for row in result["candidates"]}
    if not pairs:
        raise ValueError("missing distinct ordered pair candidates")
    coords=sorted(pairs)
    ii,jj=zip(*coords)
    sampled=h[0,list(ii),list(jj)]
    if (sampled<=-1e8).any():
        raise ValueError("rank head masked valid decoded sources")
    lp=sampled.double().log_softmax(-1).tolist()
    cached=dict(zip(coords,lp))
    ranked=[]
    for row in result["candidates"]:
        indices=tuple(row["plan"][::2])
        compat=cached[indices[:2]]
        value=row["joint_log_score"]+PAIR_RANK_COEFFICIENT*compat
        ranked.append((value,indices,{**row,"learned_pair_log_probability":compat,
                                     "ranked_joint_log_score":value}))
    ranked.sort(key=lambda entry:(-entry[0],entry[1]))
    candidates=[r for _,_,r in ranked]
    return {**result,"mode":"ranked","base_mode":base,"plan":candidates[0]["plan"],
            "candidates":candidates,"base_plan":result["plan"],
            "learned_pair_scores":len(coords),"rank_coefficient":PAIR_RANK_COEFFICIENT}


class Model(_V41):
    """V41 forward is preserved; the added compatibility head is separately decoded."""
    def __init__(self,arm="pair-rank"):
        super().__init__(arm)
        self.rank_left=nn.Linear(2*WIDTH,WIDTH)
        self.rank_right=nn.Linear(2*WIDTH,WIDTH)
        self.rank_question=nn.Linear(2*WIDTH,WIDTH,bias=False)
        self.rank_score=nn.Linear(WIDTH,1)

    def compatibility(self,candidates,question):
        left=self.rank_left(candidates)
        right=self.rank_right(candidates)
        q=self.rank_question(question)
        return self.rank_score((left[:,:,None,:]+right[:,None,:,:]+q[:,None,None,:]).tanh()).squeeze(-1)

    def forward(self,words,parts,mask,question,num_pos,num_mask,*,dynamic=False):
        batch,w,k=parts.shape
        if dynamic and batch!=1:
            raise ValueError("dynamic inference expects one episode")
        chars=F.embedding_bag(parts.reshape(batch*w,k),self.char.weight,
                              mode="mean",padding_idx=0).reshape(batch,w,WIDTH)
        emb=self.word(words)+chars
        ids=torch.arange(w,device=words.device)
        numeric=((num_pos[...,None]==ids)&num_mask[...,None]).any(1)
        emb=torch.where(numeric[...,None],self.number,emb)
        f=torch.cat((emb,question[...,None].to(emb.dtype)),-1)
        p=nn.utils.rnn.pack_padded_sequence(f,mask.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        p,_=self.encoder(p)
        z,_=nn.utils.rnn.pad_packed_sequence(p,batch_first=True,total_length=w)
        qa=(z*question[...,None]).sum(1)/question.sum(1,keepdim=True).clamp_min(1)
        doc=(z*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        pooled=torch.cat((doc,qa),-1)
        raw=z.gather(1,num_pos[...,None].expand(-1,-1,2*WIDTH))
        precedence,rank=self.precedence(raw,num_mask)
        candidates=raw+self.temporal_rank(rank[...,None])
        event_ops=self.event_operator(candidates)
        anchor=(self.anchor_key(candidates)*self.anchor_query(qa)[:,None,:]).sum(-1)/(WIDTH**.5)
        anchor=anchor.masked_fill(~num_mask,-1e9)
        attending=_soft(anchor,candidates,num_mask)
        d=self.depth(torch.cat((pooled,attending),-1))
        if dynamic:
            if not torch.isfinite(d).all():raise ValueError("nonfinite learned depth logits")
            count=DEPTHS[int(d[0].argmax())]
        else:
            count=3
        ptr=self.init_ptr(torch.cat((candidates,qa[:,None,:].expand_as(candidates)),-1)).squeeze(-1)
        ptr=ptr.masked_fill(~num_mask,-1e9)
        pair_ops=self.operand_pair_ops(candidates,qa)
        n=num_pos.shape[1]
        pair_mask=(num_mask[:,:,None]&num_mask[:,None,:])&~torch.eye(
            n,dtype=torch.bool,device=num_mask.device)[None]
        reported=pair_ops.masked_fill(~pair_mask[...,None],-1e9)
        rank_logits=self.compatibility(candidates,qa).masked_fill(~pair_mask,-1e9)
        state=self.init_state(pooled).tanh()
        prev=_soft(ptr,candidates,num_mask)
        keys=self.numeric_keys(candidates)
        out={"initial":ptr,"depth_logits":d,"anchor_logits":anchor,
             "precedence_logits":precedence,"temporal_ranks":rank,
             "event_operator_logits":event_ops.masked_fill(~num_mask[...,None],-1e9),
             "operand_pair_operator_logits":reported,"pair_operator_logits":reported,
             "pair_rank_logits":rank_logits}
        for j in range(count):
            step=self.step_embedding.weight[j].expand(batch,-1)
            x=torch.cat((self.prev_value(prev),step),-1)
            state=self.cell(x,state)
            scores=(keys*self.step_query(state)[:,None,:]).sum(-1)/(WIDTH**.5)
            scores=scores.masked_fill(~num_mask,-1e9)
            prev=_soft(scores,candidates,num_mask)
            out[POINTERS[j+1]]=scores
            recurrent_op=self.operator(torch.cat((state,prev),-1))
            correction=_soft(scores,event_ops,num_mask)
            op=recurrent_op+self.correction_weight*correction
            if j==0:
                op=op+self.pair_correction_weight*expected_pair_logits(ptr,scores,pair_ops,pair_mask)
            out[OPERATORS[j]]=op
        if dynamic:
            out.update(runtime_steps=count,predicted_depth=count)
        return out


AuthenticPairRankModel=Model

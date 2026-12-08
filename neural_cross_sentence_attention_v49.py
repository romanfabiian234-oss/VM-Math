"""Compact trainable cross-sentence residual over the V45 planner encoder."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from neural_authentic_action_feedback_v45 import (
    DEPTHS, Model as _V45, anchor_targets, choose_at_depth, choose_dynamic,
    collate as _collate, event_operator_loss,event_operator_targets,expected_pair_logits,
    loss_parts,pair_operator_loss,precedence_loss,precedence_targets,targets,training_loss,
)
from neural_gsm8k_two_step_planner import WIDTH
from neural_three_step_story_recurrent import OPS,OPERATORS,POINTERS,_soft
from neural_transfer_story import MAX_TOKENS,tokenize

ARMS={"global":"global","local":"local","active":"global","detached":"local"}
ATTENTION_WEIGHT=.5


def collate(texts,arm="ordered"):
    """Add sentence IDs from the unmodified raw punctuation structure."""
    texts=list(texts);base=_collate(texts,arm=arm)
    out=torch.full_like(base["words"],-1)
    for i,text in enumerate(texts):
        _,_,seg,_,_=tokenize(text)
        out[i,:len(seg)]=torch.tensor(seg)
    return {**base,"sentence_ids":out}


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q=nn.Linear(2*WIDTH,WIDTH,bias=False)
        self.k=nn.Linear(2*WIDTH,WIDTH,bias=False)
        self.v=nn.Linear(2*WIDTH,WIDTH,bias=False)
        self.out=nn.Linear(WIDTH,2*WIDTH,bias=False)

    def forward(self,z,mask,sentence_ids,arm):
        if (z.ndim!=3 or mask.shape!=z.shape[:2] or mask.dtype!=torch.bool
                or sentence_ids.shape!=mask.shape or sentence_ids.dtype!=torch.long
                or not 1<=z.shape[1]<=MAX_TOKENS or not (sentence_ids[mask]>=0).all()
                or arm not in ("global","local")):
            raise ValueError("invalid visible sentence lattice")
        valid=mask[:,:,None]&mask[:,None,:]
        same=sentence_ids[:,:,None]==sentence_ids[:,None,:]
        permitted=valid if arm=="global" else valid&same
        scores=torch.bmm(self.q(z),self.k(z).transpose(1,2))/(WIDTH**.5)
        # Entire padded query rows remain finite and produce exactly zero mass.
        probs=scores.masked_fill(~permitted,-1e9).softmax(-1)*permitted
        probs=probs/probs.sum(-1,keepdim=True).clamp_min(1e-8)
        cross=(probs*(valid&~same)).sum(dim=(1,2))/mask.sum(-1).clamp_min(1)
        r=self.out(torch.bmm(probs,self.v(z))).tanh()*mask[...,None]
        return r,cross


class Model(_V45):
    """Same architecture; only the new attention residual's mask differs.

    Local does not imply the rest of the base recurrent graph is local.
    Both arms use V45 linked operator feedback, without detached weights.
    """
    def __init__(self,arm="global",*,attention_weight=ATTENTION_WEIGHT):
        if arm not in ARMS:
            raise ValueError("arm must be global or local")
        if type(attention_weight) not in (int,float) or attention_weight not in (0.,ATTENTION_WEIGHT):
            raise ValueError("attention weight is fixed .5 or zero diagnostic")
        super().__init__("linked")
        self.attention_arm=ARMS[arm]
        self.attention_weight=float(attention_weight)
        self.sentence_attention=_Attention()

    def forward(self,words,parts,mask,question,num_pos,num_mask,sentence_ids,*,dynamic=False):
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
        residual,cross_mass=self.sentence_attention(z,mask,sentence_ids,self.attention_arm)
        z=z+self.attention_weight*residual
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
        state=self.init_state(pooled).tanh()
        prev=_soft(ptr,candidates,num_mask)
        keys=self.numeric_keys(candidates)
        out={"initial":ptr,"depth_logits":d,"anchor_logits":anchor,
             "precedence_logits":precedence,"temporal_ranks":rank,
             "event_operator_logits":event_ops.masked_fill(~num_mask[...,None],-1e9),
             "operand_pair_operator_logits":reported,"pair_operator_logits":reported}
        energies=[]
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
            if j+1<count:
                pred=op.softmax(-1)
                uniform=torch.full_like(pred,1./len(OPS))
                signal=pred if self.feedback_arm=="linked" else uniform
                residual=self.action_feedback(torch.cat((state,prev,signal),-1)).tanh()
                # Feedback only acts on a truly executed successor stage.
                scaled=self.feedback_weight*residual
                energies.append(scaled.square().mean(-1))
                state=state+scaled
        out["feedback_energy"]=torch.stack(energies,dim=1)
        out["cross_sentence_attention_mass"]=cross_mass
        out["attention_sequence_lengths"]=mask.sum(-1)
        if dynamic:
            out.update(runtime_steps=count,predicted_depth=count,actual_feedback_calls=len(energies))
        return out


CrossSentenceAttentionModel=Model

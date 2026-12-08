"""Numeral-specific learned question attention for grounded goal roles."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from neural_authentic_action_feedback_v45 import (
    DEPTHS, Model as _V45, anchor_targets, choose_at_depth, choose_dynamic, collate,
    event_operator_loss,event_operator_targets,expected_pair_logits,loss_parts,
    pair_operator_loss,precedence_loss,precedence_targets,targets,training_loss,
)
from neural_gsm8k_two_step_planner import WIDTH
from neural_three_step_story_recurrent import OPS,OPERATORS,POINTERS,_soft

GOAL_WEIGHT=.5
ARMS={"active":"number-specific","detached":"shared","number-specific":"number-specific","shared":"shared"}


class _GoalReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.query=nn.Linear(2*WIDTH,WIDTH,bias=False)
        self.key=nn.Linear(2*WIDTH,WIDTH,bias=False)
        self.value=nn.Linear(2*WIDTH,WIDTH,bias=False)
        self.out=nn.Linear(WIDTH,2*WIDTH,bias=False)

    def forward(self,numerals,tokens,question,num_mask,question_mask,arm):
        if (numerals.ndim!=3 or tokens.ndim!=3 or numerals.shape[0]!=tokens.shape[0]
                or question.shape!=(len(tokens),tokens.shape[-1])
                or num_mask.shape!=numerals.shape[:2] or num_mask.dtype!=torch.bool
                or question_mask.shape!=tokens.shape[:2] or question_mask.dtype!=torch.bool
                or arm not in ("number-specific","shared")):
            raise ValueError("invalid public goal-attention shapes")
        global_query=question[:,None,:].expand_as(numerals)
        local_query=global_query+numerals
        q=self.query(local_query if arm=="number-specific" else global_query)
        scores=torch.bmm(q,self.key(tokens).transpose(1,2))/(WIDTH**.5)
        valid=num_mask[...,None]&question_mask[:,None,:]
        weights=scores.masked_fill(~valid,-1e9).softmax(-1)*valid
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-8)
        residual=self.out(torch.bmm(weights,self.value(tokens))).tanh()*num_mask[...,None]
        return residual,weights


class Model(_V45):
    """Same linked-feedback backbone, only goal attention query assignment differs."""
    def __init__(self,arm="active",*,goal_weight=GOAL_WEIGHT):
        if arm not in ARMS:
            raise ValueError("arm must be active/number-specific or detached/shared")
        if type(goal_weight) not in (float,int) or goal_weight not in (0.,GOAL_WEIGHT):
            raise ValueError("goal weight is fixed .5 or neutral diagnostic zero")
        super().__init__("linked")
        self.goal_arm=ARMS[arm]
        self.goal_weight=float(goal_weight)
        self.goal_readout=_GoalReadout()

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
        goal_residual,goal_weights=self.goal_readout(raw,z,qa,num_mask,question&mask,self.goal_arm)
        raw=raw+self.goal_weight*goal_residual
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
        out["goal_attention_weights"]=goal_weights
        out["goal_question_token_count"]=(question&mask).sum(-1)
        if dynamic:
            out.update(runtime_steps=count,predicted_depth=count,actual_feedback_calls=len(energies))
        return out


GoalConditionedRolesModel=Model

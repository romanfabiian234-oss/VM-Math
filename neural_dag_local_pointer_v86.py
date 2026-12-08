"""Matched five-position lexical readout for raw V79 DAG bank slots."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from neural_gsm8k_two_step_planner import WIDTH
from neural_grounded_dag_v79 import MAX_STEPS,OPS,Model as _V79,_prob,choose,collate,plan_loss,targets

LOCAL_RADIUS=2
LOCAL_WEIGHT=.5
ARMS={"active":"local","detached":"global","control":"global","local":"local","global":"global"}


class _Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(WIDTH,2*WIDTH,bias=False)
        nn.init.zeros_(self.project.weight)

    def summaries(self,tokens,mask,num_pos,num_mask,arm):
        if (tokens.ndim!=3 or mask.shape!=tokens.shape[:2] or mask.dtype!=torch.bool
                or num_pos.shape!=num_mask.shape or num_mask.dtype!=torch.bool
                or num_pos.shape[0]!=tokens.shape[0] or arm not in ("local","global")):
            raise ValueError("invalid raw lexical candidate geometry")
        T=tokens.shape[1]
        p=torch.arange(T,device=tokens.device)
        numeric=((num_pos[...,None]==p)&num_mask[...,None]).any(1)
        range_mask=(p-num_pos[...,None]).abs()<=LOCAL_RADIUS
        eligible=range_mask&mask[:,None,:]&~numeric[:,None,:]&num_mask[...,None]
        weight=eligible.to(tokens.dtype)
        local=torch.bmm(weight,tokens)/weight.sum(-1,keepdim=True).clamp_min(1)
        average=(local*num_mask[...,None]).sum(1,keepdim=True)/num_mask.sum(1,keepdim=True)[...,None].clamp_min(1)
        return (local if arm=="local" else average.expand_as(local))*num_mask[...,None]

    def forward(self,tokens,mask,num_pos,num_mask,arm):
        return self.project(self.summaries(tokens,mask,num_pos,num_mask,arm)).tanh()*num_mask[...,None]


class Model(_V79):
    """Same V79 conditioned soft rollout; only residual scope is changed."""
    def __init__(self,arm="active",*,allow_same_ref=True,local_weight=LOCAL_WEIGHT):
        if arm not in ARMS or type(local_weight) not in (float,int) or local_weight not in (0.,LOCAL_WEIGHT):
            raise ValueError("unknown scope arm or residual weight")
        super().__init__("conditioned",allow_same_ref=allow_same_ref)
        self.local_arm=ARMS[arm]
        self.local_weight=float(local_weight)
        self.local_pointer=_Readout()

    def forward(self,words,parts,mask,question,num_pos,num_mask,*,dynamic=False):
        b,w,k=parts.shape
        if dynamic and b!=1:raise ValueError("dynamic STOP is single-episode")
        if not 1<=num_pos.shape[1]<=16:
            raise ValueError("raw physical numeral slots exceed capacity")
        chars=F.embedding_bag(parts.reshape(b*w,k),self.char.weight,
                              mode="mean",padding_idx=0).reshape(b,w,WIDTH)
        emb=self.word(words)+chars
        local_residual=self.local_pointer(emb,mask,num_pos,num_mask,self.local_arm)
        coord=torch.arange(w,device=words.device)
        numeric=((num_pos[...,None]==coord)&num_mask[...,None]).any(1)
        emb=torch.where(numeric[...,None],self.number,emb)
        features=torch.cat((emb,question[...,None].to(emb.dtype)),-1)
        seq=nn.utils.rnn.pack_padded_sequence(features,mask.sum(1).cpu(),
                                              batch_first=True,enforce_sorted=False)
        seq,_=self.encoder(seq)
        z,_=nn.utils.rnn.pad_packed_sequence(seq,batch_first=True,total_length=w)
        q=(z*question[...,None]).sum(1)/question.sum(1,keepdim=True).clamp_min(1)
        d=(z*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        visible=z.gather(1,num_pos[...,None].expand(-1,-1,2*WIDTH))
        visible=visible+self.local_weight*local_residual
        state=self.initial(torch.cat((d,q),-1)).tanh()
        slots=[]
        heads={key:[] for key in ("left_logits","right_logits","operator_logits","stop_logits","candidate_mask")}
        for t in range(MAX_STEPS):
            empty=visible.new_zeros((b,MAX_STEPS-len(slots),2*WIDTH))
            bank=torch.cat((visible,*[slot[:,None] for slot in slots],empty),1)
            present=torch.arange(MAX_STEPS,device=words.device)[None,:]<t
            candidate=torch.cat((num_mask,present.expand(b,-1)),1)
            keys=self.source_keys(bank)
            step=self.step.weight[t].expand(b,-1)
            query=torch.cat((state,step,q),-1)
            l=(keys*self.left_query(query)[:,None]).sum(-1)/(WIDTH**.5)
            l=l.masked_fill(~candidate,-1e9)
            lp=_prob(l,candidate)
            left=torch.bmm(lp[:,None],bank).squeeze(1)
            # Same head and context-width input: only the dependency on the
            # first port's soft selected context is removed in the control.
            context=left if self.arm=="conditioned" else q
            r=(keys*self.right_query(torch.cat((query,context),-1))[:,None]).sum(-1)/(WIDTH**.5)
            r=r.masked_fill(~candidate,-1e9)
            if not self.allow_same_ref:
                # Optional distinct-only diagnostic; real verified corpus
                # deliberately allows repeated raw/prior sources in both arms.
                r=r+torch.log1p(-lp.clamp(max=1-1e-6))
                r=r.masked_fill(~candidate,-1e9)
            right=torch.bmm(_prob(r,candidate)[:,None],bank).squeeze(1)
            op=self.operator(torch.cat((state,step,q,left,right),-1))
            slot=self.slot(torch.cat((state,left,right,op.softmax(-1)),-1))
            state=self.cell(slot,state)
            stop=self.termination(torch.cat((state,slot),-1))
            slots.append(slot)
            for key,value in zip(heads,(l,r,op,stop,candidate)):
                heads[key].append(value)
            if dynamic:
                if not torch.isfinite(stop).all():
                    raise ValueError("nonfinite termination head")
                # A later decoder validates MIN_STEPS instead of silently
                # fixing a premature learned STOP or forcing a cap STOP.
                if int(stop[0].argmax())==1:
                    break
        result={k:torch.stack(v,1) for k,v in heads.items()}
        if dynamic:result["runtime_steps"]=len(slots)
        return result


DAGLocalPointerModel=Model

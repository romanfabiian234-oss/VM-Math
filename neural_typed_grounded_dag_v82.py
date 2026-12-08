"""Factorized visible-number/prior-slot type evidence for real DAG selection."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from neural_gsm8k_two_step_planner import WIDTH
from neural_grounded_dag_v79 import (
    MAX_STEPS, Model as _V79, _prob, choose,collate,plan_loss,targets,
)

REF_TYPES=("raw","step")
ARMS={"active":"typed","detached":"neutral","typed":"typed","neutral":"neutral"}


def reference_type_targets(plan_targets,num_mask):
    """Training-only supervised kinds from packed verified V79 references."""
    if num_mask.ndim!=2 or num_mask.dtype!=torch.bool:
        raise ValueError("invalid physical source mask")
    b,n=num_mask.shape
    out={}
    for k in ("left","right"):
        p=plan_targets[k].to(num_mask.device)
        if p.shape!=(b,MAX_STEPS) or p.dtype!=torch.long:
            raise ValueError("incompatible packed operand labels")
        valid=p!=-1
        steps=torch.arange(MAX_STEPS,device=p.device)[None].expand_as(p)
        raw=valid&(p<n)
        if (valid&(p<0)).any() or (valid&(p>=n)&((p-n)>=steps)).any():
            raise ValueError("invalid or future reference supervision")
        row=torch.arange(b,device=p.device)[:,None].expand_as(p)
        if not num_mask[row[raw],p[raw]].all():
            raise ValueError("type supervision points to padded numeral")
        out[k]=torch.where(valid,(p>=n).long(),-1)
    return out


def reference_type_loss(out,targets):
    """Equal auxiliary left/right type CE for both treatment and control."""
    available=out["type_mask"]
    if available.ndim!=3 or available.shape[-1]!=len(REF_TYPES) or available.dtype!=torch.bool:
        raise ValueError("invalid type lattice")
    losses=[]; receipt={}
    for key in ("left","right"):
        z=out[key+"_type_logits"]
        y=targets[key].to(z.device)
        if z.shape!=available.shape or y.shape!=z.shape[:2] or y.dtype!=torch.long:
            raise ValueError("bad type supervision shape")
        sel=y!=-1
        if not sel.any():
            loss=z.reshape(-1)[:0].sum();hits=0
        else:
            pred=z[sel];gold=y[sel];possible=available[sel]
            if (not ((0<=gold)&(gold<len(REF_TYPES))).all()
                    or not possible.gather(1,gold[:,None]).all()
                    or not torch.isfinite(pred[possible]).all()):
                raise ValueError("truth type not available for supervised step")
            pred=pred.masked_fill(~possible,float("-inf"))
            loss=F.cross_entropy(pred,gold)
            hits=int((pred.argmax(-1)==gold).sum())
        losses.append(loss)
        receipt.update({key+"_labeled":int(sel.sum()),key+"_type_exact":hits,
                        key+"_type_ce":float(loss.detach())})
    total=sum(losses)/len(losses)
    return total,{**receipt,"type_loss":float(total.detach())}


class Model(_V79):
    """Same conditioned V79 base and learned type heads in both arms."""

    def __init__(self,arm="active",*,type_weight=1.,allow_same_ref=True):
        if (arm not in ARMS or type(type_weight) not in (int,float)
                or type_weight not in (0.,1.)):
            raise ValueError("unknown type arm or zero-parity diagnostic")
        super().__init__("conditioned",allow_same_ref=allow_same_ref)
        self.type_arm=ARMS[arm]
        self.type_weight=float(type_weight)
        self.left_type=nn.Linear(4*WIDTH,2)
        self.right_type=nn.Linear(6*WIDTH,2)

    def type_prior(self,type_logits,type_mask):
        if type_logits.shape!=type_mask.shape or type_mask.dtype!=torch.bool:
            raise ValueError("invalid operand type lattice")
        scores=type_logits if self.type_arm=="typed" else torch.zeros_like(type_logits)
        scores=scores.masked_fill(~type_mask,-1e9)
        return scores.log_softmax(-1).masked_fill(~type_mask,0.)

    def forward(self,words,parts,mask,question,num_pos,num_mask,*,dynamic=False):
        b,w,k=parts.shape
        if dynamic and b!=1:raise ValueError("dynamic STOP is single-episode")
        if not 1<=num_pos.shape[1]<=16:
            raise ValueError("raw physical numeral slots exceed capacity")
        chars=F.embedding_bag(parts.reshape(b*w,k),self.char.weight,
                              mode="mean",padding_idx=0).reshape(b,w,WIDTH)
        emb=self.word(words)+chars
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
        state=self.initial(torch.cat((d,q),-1)).tanh()
        slots=[]
        heads={key:[] for key in ("left_logits","right_logits","operator_logits","stop_logits","candidate_mask","left_type_logits","right_type_logits","type_mask")}
        raw_width=visible.shape[1]
        kinds=(torch.arange(raw_width+MAX_STEPS,device=words.device)>=raw_width).long()
        for t in range(MAX_STEPS):
            empty=visible.new_zeros((b,MAX_STEPS-len(slots),2*WIDTH))
            bank=torch.cat((visible,*[slot[:,None] for slot in slots],empty),1)
            present=torch.arange(MAX_STEPS,device=words.device)[None,:]<t
            candidate=torch.cat((num_mask,present.expand(b,-1)),1)
            keys=self.source_keys(bank)
            step=self.step.weight[t].expand(b,-1)
            query=torch.cat((state,step,q),-1)
            l=(keys*self.left_query(query)[:,None]).sum(-1)/(WIDTH**.5)
            type_mask=torch.stack((num_mask.any(1),present.expand(b,-1).any(1)),dim=-1)
            ltype=self.left_type(query).masked_fill(~type_mask,-1e9)
            lprior=self.type_prior(ltype,type_mask)
            l=(l+self.type_weight*lprior[:,kinds]).masked_fill(~candidate,-1e9)
            lp=_prob(l,candidate)
            left=torch.bmm(lp[:,None],bank).squeeze(1)
            # Same head and context-width input: only the dependency on the
            # first port's soft selected context is removed in the control.
            context=left
            rq=torch.cat((query,context),-1)
            r=(keys*self.right_query(rq)[:,None]).sum(-1)/(WIDTH**.5)
            rtype=self.right_type(rq).masked_fill(~type_mask,-1e9)
            rprior=self.type_prior(rtype,type_mask)
            r=(r+self.type_weight*rprior[:,kinds]).masked_fill(~candidate,-1e9)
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
            for key,value in zip(heads,(l,r,op,stop,candidate,ltype,rtype,type_mask)):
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


TypedGroundedDAGModel=Model

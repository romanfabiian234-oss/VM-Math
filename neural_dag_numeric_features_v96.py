"""Matched true-value versus within-story rotation V90 numeric feature test."""
from __future__ import annotations

from hashlib import sha256

import torch
from torch import nn
from torch.nn import functional as F

from neural_dag_joint_pointers_v90 import (
    MAX_STEPS,OPS,Model as _V90,_prob,choose,collate as _collate,joint_pair_loss,targets,
)
from neural_gsm8k_two_step_planner import WIDTH
from neural_transfer_story import tokenize

ARMS=("active","control")
VALUE_LIMIT=127
BITS=7
FEATURE_WIDTH=1+BITS+3*10


class NumericDomainError(ValueError):
    """A printed raw literal exceeds the declared 0..127 experiment."""


def _inventory(text):
    words,nums,_,q0,_=tokenize(text)
    values=[]
    for j in nums:
        literal=words[j].lstrip("0") or "0"
        if len(literal)>3 or int(literal)>VALUE_LIMIT:
            raise NumericDomainError("raw visible decimal literal outside 0..127")
        values.append(int(literal))
    # Keep the counterfactual rotation the same when only the final question
    # changes in a shared body. Fall back to whole raw tokens on no delimiter.
    story=" ".join(words[:q0] if q0 else words)
    return values,story


def visible_values(text,arm="active"):
    """Audit-visible values supplied only as learned input features."""
    if arm not in ARMS:raise ValueError("arm must be active or control")
    values,story=_inventory(text)
    n=len(values)
    if arm=="active" or n<2:return values
    seed=int.from_bytes(sha256(story.encode("utf-8")).digest()[:8],"big")
    # A nonzero permutation affects actual values whenever the inventory
    # permits it; constant rows necessarily have no value-level alternative.
    for shift_index in range(n-1):
        k=1+(seed+shift_index)%(n-1)
        rotated=values[k:]+values[:k]
        if rotated!=values:return rotated
    return values


def _features(values):
    v=torch.tensor(values,dtype=torch.long)
    bits=((v[:,None]>>torch.arange(BITS-1,-1,-1))&1).float()
    units=v.remainder(10);tens=(v//10).remainder(10);hundreds=v//100
    decimal=F.one_hot(torch.stack((hundreds,tens,units),dim=-1),10).flatten(1).float()
    return torch.cat((v[:,None].float()/VALUE_LIMIT,bits,decimal),dim=-1)


def collate(texts,arm="active"):
    if arm not in ARMS:raise ValueError("arm must be active or control")
    texts=list(texts)
    batch=_collate(texts)
    values=torch.zeros((*batch["num_pos"].shape,FEATURE_WIDTH),dtype=torch.float32)
    for j,text in enumerate(texts):
        v=visible_values(text,arm)
        if len(v)!=int(batch["num_mask"][j].sum()):
            raise ValueError("stable physical numeral positions required")
        if v:values[j,:len(v)]=_features(v)
    return {**batch,"numeric_features":values}


class Model(_V90):
    """Same active-interaction V90 base and learned projection in both arms."""
    def __init__(self,arm="active",*,allow_same_ref=True):
        if arm not in ARMS:raise ValueError("arm must be active or control")
        super().__init__("active",allow_same_ref=allow_same_ref)
        self.numeric_arm=arm
        self.numeric_projection=nn.Linear(FEATURE_WIDTH,2*WIDTH,bias=False)
        self.numeric_gain=nn.Parameter(torch.zeros(()))

    def forward(self,words,parts,mask,question,num_pos,num_mask,numeric_features,*,dynamic=False):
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
        if (numeric_features.shape!=(*num_mask.shape,FEATURE_WIDTH)
                or not numeric_features.is_floating_point()
                or not torch.isfinite(numeric_features[num_mask]).all()):
            raise ValueError("numeric features do not align with physical raw slots")
        safe=numeric_features.to(visible.dtype).masked_fill(~num_mask[...,None],0.)
        delta=self.numeric_projection(safe).tanh()*num_mask[...,None]
        visible=visible+self.numeric_gain*delta
        state=self.initial(torch.cat((d,q),-1)).tanh()
        slots=[]
        heads={key:[] for key in ("left_logits","right_logits","operator_logits","stop_logits","candidate_mask","joint_logits","joint_mask")}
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
            context=left
            r=(keys*self.right_query(torch.cat((query,context),-1))[:,None]).sum(-1)/(WIDTH**.5)
            r=r.masked_fill(~candidate,-1e9)
            if not self.allow_same_ref:
                # Optional distinct-only diagnostic; real verified corpus
                # deliberately allows repeated raw/prior sources in both arms.
                r=r+torch.log1p(-lp.clamp(max=1-1e-6))
                r=r.masked_fill(~candidate,-1e9)
            possible=candidate[:,:,None]&candidate[:,None,:]
            if not self.allow_same_ref:
                possible=possible&~torch.eye(bank.shape[1],device=bank.device,dtype=torch.bool)[None]
            pair=self.compatibility(bank,q)
            delta=self.pair_component(pair,possible)
            joint=(l[:,:,None]+r[:,None,:]+self.pair_gain*delta).masked_fill(~possible,-1e9)
            jp=_prob(joint.flatten(1),possible.flatten(1)).reshape_as(joint)
            left=torch.bmm(jp.sum(-1)[:,None],bank).squeeze(1)
            right=torch.bmm(jp.sum(-2)[:,None],bank).squeeze(1)
            op=self.operator(torch.cat((state,step,q,left,right),-1))
            slot=self.slot(torch.cat((state,left,right,op.softmax(-1)),-1))
            state=self.cell(slot,state)
            stop=self.termination(torch.cat((state,slot),-1))
            slots.append(slot)
            for key,value in zip(heads,(l,r,op,stop,candidate,joint,possible)):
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


@torch.inference_mode()
def score_row(model,row,*,arm=None):
    text=row.get("prompt",row.get("text")) if isinstance(row,dict) else row
    try:
        x=collate([text],model.numeric_arm if arm is None else arm)
    except NumericDomainError:
        return dict(status="refused",reason="raw_literal_outside_0_127",plan=None,path=None,
                    model_steps=0,decoded_steps=0,operand_pairs_scored=0)
    result=choose(model(**x,dynamic=True),num_count=int(x["num_mask"][0].sum()),
                  row=0,allow_same_ref=model.allow_same_ref)
    return {**result,"path":result.get("plan")}


GroundedNumericFeaturesModel=Model

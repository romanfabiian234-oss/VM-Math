"""Scratch autoregressive text-to-DAG planner with an all-soft state prefix."""
from __future__ import annotations

from itertools import product

import torch
from torch import nn
from torch.nn import functional as F

from neural_gsm8k_two_step_planner import Model as _Base,OPS,WIDTH,collate

ARMS=("conditioned","neutral")
MIN_STEPS=2
MAX_STEPS=4


def _prob(logits,mask):
    p=logits.masked_fill(~mask,-1e9).softmax(-1)*mask
    return p/p.sum(-1,keepdim=True).clamp_min(1e-8)


class Model(_Base):
    """Both arms learn soft contextual state slots, never numeric operations."""

    def __init__(self,arm="conditioned",*,allow_same_ref=True):
        if arm not in ARMS or type(allow_same_ref) is not bool:
            raise ValueError("invalid arm or reference-reuse policy")
        super().__init__("ordered")
        self.arm=arm
        self.allow_same_ref=allow_same_ref
        del self.pointer,self.ops
        d=2*WIDTH
        self.initial=nn.Linear(2*d,WIDTH)
        self.step=nn.Embedding(MAX_STEPS,WIDTH)
        self.source_keys=nn.Linear(d,WIDTH)
        self.left_query=nn.Linear(2*WIDTH+d,WIDTH)
        self.right_query=nn.Linear(2*WIDTH+2*d,WIDTH)
        self.operator=nn.Sequential(nn.Linear(2*WIDTH+3*d,d),nn.Tanh(),nn.Linear(d,len(OPS)))
        self.slot=nn.Sequential(nn.Linear(WIDTH+2*d+len(OPS),d),nn.Tanh(),nn.Linear(d,d))
        self.cell=nn.GRUCell(d,WIDTH)
        self.termination=nn.Linear(WIDTH+d,2)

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


def _as_class(ref,raw_mask,step):
    if not isinstance(ref,(list,tuple)) or len(ref)!=2:
        raise ValueError("expected typed raw/step reference")
    source,i=ref;n=len(raw_mask)
    if type(i) is not int or i<0:
        raise ValueError("invalid physical reference")
    if source=="raw" and i<n and bool(raw_mask[i]):
        return i
    if source=="step" and i<step:
        return n+i
    raise ValueError("pointer outside physical/raw or prior slots")


def targets(plans,num_mask,*,allow_same_ref=True):
    """Training-only route/class labels; no gold enters either raw rollout."""
    if not isinstance(num_mask,torch.Tensor) or num_mask.ndim!=2 or num_mask.dtype!=torch.bool:
        raise ValueError("expected physical numeral mask")
    if type(allow_same_ref) is not bool or len(plans)!=len(num_mask):
        raise ValueError("plan batch does not match raw numeric mask")
    result={k:torch.full((len(plans),MAX_STEPS),-1,dtype=torch.long,device=num_mask.device)
            for k in ("left","right","operator","stop")}
    for b,path in enumerate(plans):
        if isinstance(path,dict):path=path["path"]
        if not isinstance(path,(list,tuple)) or not MIN_STEPS<=len(path)<=MAX_STEPS:
            raise ValueError("verified plan depth outside 2–4")
        for i,a in enumerate(path):
            if not isinstance(a,dict) or a.get("op") not in OPS:
                raise ValueError("invalid verified operator class")
            l=_as_class(a["left"],num_mask[b],i);r=_as_class(a["right"],num_mask[b],i)
            if l==r and not allow_same_ref:raise ValueError("step repeats a physical reference")
            for key,value in zip(result,(l,r,OPS.index(a["op"]),int(i==len(path)-1))):
                result[key][b,i]=value
    return result


def plan_loss(logits,labels):
    """Mean CE over four supervised heads, with depth-masked suffix ignored."""
    valid=labels["stop"]!=-1
    if not valid.any():
        raise ValueError("empty verified plan loss")
    candidate=logits["candidate_mask"]
    results={}
    for name in ("left","right","operator","stop"):
        p=logits[name+"_logits"]
        y=labels[name].to(p.device)
        j=valid.to(p.device)
        if y.shape!=p.shape[:2] or not torch.equal(j,y!=-1):
            raise ValueError("invalid plan supervision masks")
        t=y[j]
        if name in ("left","right"):
            if not ((0<=t)&(t<p.shape[-1])).all() or not candidate[j].gather(1,t[:,None]).all():
                raise ValueError("teacher label points to unavailable or future slot")
        results[name]=F.cross_entropy(p[j],t)
    return sum(results.values())/len(results),results


def choose(logits,num_count=None,*,row=0,allow_same_ref=True):
    """Truth-free terminal decoding with exact ordered source pair selection."""
    if type(row) is not int or row<0 or type(allow_same_ref) is not bool:
        raise ValueError("invalid batch index")
    values={}
    for key in ("left_logits","right_logits","operator_logits","stop_logits","candidate_mask"):
        z=logits[key]
        if z.ndim!=3 or row>=len(z):
            raise ValueError("unexpected routed output shape")
        values[key]=z[row].detach()
    left,right,op,stop,available=values.values()
    steps,width=left.shape;raw=width-MAX_STEPS
    if (not 1<=steps<=MAX_STEPS or not 1<=raw<=16 or right.shape!=left.shape
            or op.shape!=(steps,len(OPS)) or stop.shape!=(steps,2)
            or available.shape!=left.shape or available.dtype!=torch.bool
            or any(not z.is_floating_point() or not torch.isfinite(z).all() for z in (left,right,op,stop))):
        raise ValueError("bad plan logits or masks")
    n=raw if num_count is None else num_count
    if type(n) is not int or not 0<=n<=raw:
        raise ValueError("invalid physical caller count")
    base=dict(plan=None,status="refused",reason=None,model_steps=steps,
              decoded_steps=0,operand_pairs_scored=0,positive_domain_not_checked=True,
              allow_same_ref=allow_same_ref)
    if "runtime_steps" in logits and logits["runtime_steps"]!=steps:
        return {**base,"reason":"inconsistent_dynamic_receipt"}
    if available[:,n:raw].any() or not torch.equal(available[:, :raw],available[:1,:raw].expand(steps,-1)):
        return {**base,"reason":"inconsistent_physical_availability"}

    def ref(i):
        return ("raw",i) if i<raw else ("step",i-raw)
    path=[]
    for t in range(steps):
        expected=torch.arange(MAX_STEPS,device=available.device)<t
        if not torch.equal(available[t,raw:],expected):
            return {**base,"reason":"invalid_future_slot_mask"}
        ids=available[t].nonzero().flatten().tolist()
        if len(ids)<(1 if allow_same_ref else 2):
            return {**base,"reason":"too_few_references_for_policy"}
        l=left[t].tolist();r=right[t].tolist()
        k=1 if allow_same_ref else 2
        a=sorted(ids,key=lambda i:(-l[i],i))[:k]
        b=sorted(ids,key=lambda i:(-r[i],i))[:k]
        candidates=[(-(l[i]+r[j]),i,j) for i,j in product(a,b) if allow_same_ref or i!=j]
        base["operand_pairs_scored"]+=len(candidates)
        _,i,j=min(candidates)
        path.append(dict(op=OPS[int(op[t].argmax())],left=ref(i),right=ref(j)))
        base["decoded_steps"]+=1
        if int(stop[t].argmax())==1:
            if t+1<MIN_STEPS:
                return {**base,"reason":"premature_stop"}
            return {**base,"plan":path,"status":"selected","reason":"learned_stop"}
    return {**base,"reason":"no_learned_stop_within_bound"}


GroundedDAGModel=Model

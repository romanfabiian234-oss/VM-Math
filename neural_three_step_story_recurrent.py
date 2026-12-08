"""Original fixed-three-step text planner with matched carry/reset ablation."""
from __future__ import annotations

from itertools import product

import torch
from torch import nn
from torch.nn import functional as F

from neural_gsm8k_two_step_planner import Model as _Base,OPS,WIDTH,collate

POINTERS=("initial","operand1","operand2","operand3")
OPERATORS=("op1","op2","op3")
STEPS=3


def _soft(pointers,candidates,num_mask):
    p=pointers.softmax(-1)*num_mask
    p=p/p.sum(-1,keepdim=True).clamp_min(1e-8)
    return torch.bmm(p[:,None,:],candidates).squeeze(1)


class Model(_Base):
    """Same text encoder and shared recurrent parameters in both conditions."""
    def __init__(self,arm="carry"):
        if arm not in ("carry","reset"):
            raise ValueError("arm must be carry or reset")
        super().__init__("ordered")
        self.arm=arm
        del self.pointer,self.ops
        self.init_ptr=nn.Linear(4*WIDTH,1)
        self.init_state=nn.Linear(4*WIDTH,WIDTH)
        self.prev_value=nn.Linear(2*WIDTH,WIDTH)
        self.step_embedding=nn.Embedding(STEPS,WIDTH)
        self.cell=nn.GRUCell(2*WIDTH,WIDTH)
        self.step_query=nn.Linear(WIDTH,WIDTH)
        self.numeric_keys=nn.Linear(2*WIDTH,WIDTH)
        self.operator=nn.Sequential(nn.Linear(3*WIDTH,WIDTH),nn.Tanh(),nn.Linear(WIDTH,len(OPS)))

    def forward(self,words,parts,mask,question,num_pos,num_mask):
        batch,w,k=parts.shape
        chars=F.embedding_bag(parts.reshape(batch*w,k),self.char.weight,
                              mode="mean",padding_idx=0).reshape(batch,w,WIDTH)
        emb=self.word(words)+chars
        ids=torch.arange(w,device=words.device)
        numeric=((num_pos[...,None]==ids)&num_mask[...,None]).any(1)
        emb=torch.where(numeric[...,None],self.number,emb)
        raw=torch.cat((emb,question[...,None].to(emb.dtype)),-1)
        p=nn.utils.rnn.pack_padded_sequence(raw,mask.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        p,_=self.encoder(p)
        z,_=nn.utils.rnn.pad_packed_sequence(p,batch_first=True,total_length=w)
        qa=(z*question[...,None]).sum(1)/question.sum(1,keepdim=True).clamp_min(1)
        doc=(z*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        candidates=z.gather(1,num_pos[...,None].expand(-1,-1,2*WIDTH))
        ptr=self.init_ptr(torch.cat((candidates,qa[:,None,:].expand_as(candidates)),-1)).squeeze(-1)
        ptr=ptr.masked_fill(~num_mask,-1e9)
        init=self.init_state(torch.cat((doc,qa),-1)).tanh()
        prev=_soft(ptr,candidates,num_mask)
        keys=self.numeric_keys(candidates)
        out={"initial":ptr}
        state=init
        for j in range(STEPS):
            # Reset retains the same previous-pointer path as carry: the
            # only ablated connection here is the recurrent latent state.
            step=self.step_embedding.weight[j].expand(batch,-1)
            x=torch.cat((self.prev_value(prev),step),-1)
            state=self.cell(x,state if self.arm=="carry" else init)
            scores=(keys*self.step_query(state)[:,None,:]).sum(-1)/(WIDTH**.5)
            scores=scores.masked_fill(~num_mask,-1e9)
            prev=_soft(scores,candidates,num_mask)
            out[POINTERS[j+1]]=scores
            out[OPERATORS[j]]=self.operator(torch.cat((state,prev),-1))
        return out


def targets(plans,num_counts=None):
    plans=list(plans)
    ns=[None]*len(plans) if num_counts is None else list(num_counts)
    if not plans or len(ns)!=len(plans):raise ValueError("invalid target batch")
    out={k:[] for k in (*POINTERS,*OPERATORS)}
    for plan,n in zip(plans,ns):
        if not isinstance(plan,(tuple,list)) or len(plan)!=7:
            raise ValueError("expected seven-field fixed-three-step plan")
        ptr=plan[::2];op=plan[1::2]
        if (any(type(j) is not int or j<0 for j in ptr) or len(set(ptr))!=4
                or any(a not in OPS for a in op)
                or (n is not None and (type(n) is not int or max(ptr)>=n))):
            raise ValueError("invalid or repeated training source")
        for k,v in zip((*POINTERS,*OPERATORS),(*ptr,*(OPS.index(o) for o in op))):
            out[k].append(v)
    return {k:torch.tensor(v,dtype=torch.long) for k,v in out.items()}


def choose(logits,num_count=None,*,row=0):
    """Exact additive best distinct assignment using at most 4^4 candidates."""
    if type(row) is not int or row<0:raise ValueError("invalid row")
    def vector(name):
        p=logits[name]
        if p.ndim==2:
            if row>=len(p):raise ValueError("invalid row")
            p=p[row]
        if p.ndim!=1 or not p.is_floating_point() or not torch.isfinite(p).all():
            raise ValueError("invalid planner logits")
        return p.detach().cpu().tolist()
    ptrs=[vector(k) for k in POINTERS]
    if len({len(x) for x in ptrs})!=1:raise ValueError("pointer width mismatch")
    width=len(ptrs[0]);n=width if num_count is None else num_count
    if type(n) is not int or not 0<=n<=width:raise ValueError("invalid numeric count")
    eligible=[i for i in range(n) if all(p[i]>-1e8 for p in ptrs)]
    out=dict(plan=None,status="refused",reason="too_few_distinct_sources",
             combinations_considered=0,combinations_scored=0,physical_numeric_slots=len(eligible))
    if len(eligible)<4:return out
    top=[sorted(eligible,key=lambda j:(-p[j],j))[:4] for p in ptrs]
    best=None
    for src in product(*top):
        out["combinations_considered"]+=1
        if len(set(src))!=4:continue
        out["combinations_scored"]+=1
        rank=(-sum(p[j] for p,j in zip(ptrs,src)),src)
        if best is None or rank<best:best=rank
    plan=[best[1][0]]
    for k,j in zip(OPERATORS,best[1][1:]):
        z=vector(k)
        if len(z)!=len(OPS):raise ValueError("operator width mismatch")
        plan.extend((OPS[max(range(len(z)),key=lambda i:(z[i],-i))],j))
    return {**out,"plan":plan,"status":"selected","reason":"distinct_sources"}


ThreeStepStoryPlanner=Model

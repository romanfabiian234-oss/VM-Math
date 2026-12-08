"""Experimental text-only neural pointer router for bounded transfer stories."""
from __future__ import annotations

import math
import re
import zlib
from collections.abc import Mapping

import torch
from torch import nn

from neural_hidden_rule_ordinal_chain import _center
from neural_ordinal_bounded_decode import decode_grid

VOCAB = 4096
WIDTH = 24
MAX_TOKENS = 192
MAX_NUMBERS = 16
MAX_VALUE = 31
TOKEN = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|[0-9]+|[^\w\s]", re.UNICODE)
DIGIT = re.compile(r"[0-9]+", re.ASCII)


def tokenize(text):
    """Identical decimal-token inventory and offsets for both model arms."""
    if not isinstance(text,str):
        raise ValueError("text must be raw English string")
    matches=list(TOKEN.finditer(text.lower()))
    if not 0<len(matches)<=MAX_TOKENS:
        raise ValueError("text length outside token budget")
    tokens=[m.group() for m in matches]
    numbers=[i for i,t in enumerate(tokens) if DIGIT.fullmatch(t)]
    if len(numbers)>MAX_NUMBERS:
        raise ValueError("too many numeric tokens")
    # A question segment is separated by generic punctuation; no actor names
    # or relation words receive special symbolic processing.
    ending=[i for i,t in enumerate(tokens[:-1]) if t in (".","!","?","\n")]
    q0=ending[-1]+1 if ending else 0
    segments=[];seg=0
    for t in tokens:
        segments.append(seg)
        if t in (".","!","?"):
            seg+=1
    q_identifiers={t for t in tokens[q0:] if t.isalpha()}
    return tokens,numbers,segments,q0,q_identifiers


def collate(texts):
    """Return only raw-text-derived input tensors; no labels or hidden metadata."""
    raw=[tokenize(t) for t in texts]
    if not raw:
        raise ValueError("empty batch")
    b=len(raw);w=max(len(x[0]) for x in raw);n=max(1,max(len(x[1]) for x in raw))
    tok=torch.zeros(b,w,dtype=torch.long)
    token_mask=torch.zeros(b,w,dtype=torch.bool)
    num_pos=torch.zeros(b,n,dtype=torch.long)
    num_mask=torch.zeros(b,n,dtype=torch.bool)
    seg=torch.full((b,w),-1,dtype=torch.long)
    qmask=torch.zeros(b,w,dtype=torch.bool)
    eq=torch.zeros(b,w,dtype=torch.float32)
    for row,(tt,nnn,ss,q0,qq) in enumerate(raw):
        t=len(tt);m=len(nnn)
        tok[row,:t]=torch.tensor([1+zlib.crc32(x.encode())%(VOCAB-1) for x in tt])
        token_mask[row,:t]=True
        num_pos[row,:m]=torch.tensor(nnn,dtype=torch.long)
        num_mask[row,:m]=True
        seg[row,:t]=torch.tensor(ss)
        qmask[row,q0:t]=True
        eq[row,:t]=torch.tensor([float(v in qq) for v in tt])
    return dict(tokens=tok,token_mask=token_mask,num_pos=num_pos,num_mask=num_mask,
                segment=seg,question_mask=qmask,question_equal=eq)


class Model(nn.Module):
    """Matched parameters. Relational arm retains token sequence in a GRU.

    Both arms receive each token, question bag, clause bag, and exact generic
    token-equality flag. The lexical control's GRU sees one token independently,
    and answerability uses a symmetric bag reduction, so it cannot encode
    order within a clause or across clauses.
    """
    def __init__(self,arm="relational"):
        super().__init__()
        if arm not in ("relational","lexical"):
            raise ValueError("arm must be relational or lexical")
        self.arm=arm
        self.embedding=nn.Embedding(VOCAB,WIDTH,padding_idx=0)
        self.compose=nn.Linear(WIDTH*3+2,WIDTH)
        self.encoder=nn.GRU(WIDTH,WIDTH,bidirectional=True,batch_first=True)
        self.pointer=nn.Linear(2*WIDTH,3)
        self.operator=nn.Linear(2*WIDTH,6)
        self.support=nn.Linear(2*WIDTH,2)

    def forward(self,tokens,token_mask,num_pos,num_mask,segment,question_mask,question_equal):
        emb=self.embedding(tokens)
        qweight=question_mask.to(emb.dtype)
        question=(emb*qweight[...,None]).sum(1)/qweight.sum(1,keepdim=True).clamp_min(1)
        same=(segment[...,None]==segment[:,None,:])&token_mask[:,None,:]
        sw=same.to(emb.dtype)
        clause=torch.bmm(sw,emb)/sw.sum(-1,keepdim=True).clamp_min(1)
        features=torch.cat((emb,clause,question[:,None,:].expand_as(emb),
                            question_equal[...,None].to(emb.dtype),qweight[...,None]),-1)
        value=self.compose(features).tanh()
        if self.arm=="relational":
            lengths=token_mask.sum(1).cpu()
            packed=nn.utils.rnn.pack_padded_sequence(value,lengths,batch_first=True,enforce_sorted=False)
            encoded,_=self.encoder(packed)
            latent,_=nn.utils.rnn.pad_packed_sequence(encoded,batch_first=True,
                                                      total_length=tokens.shape[1])
        else:
            b,w,_=value.shape
            latent,_=self.encoder(value.reshape(b*w,1,WIDTH))
            latent=latent.reshape(b,w,2*WIDTH)
        weights=token_mask.to(latent.dtype)
        summary=(latent*weights[...,None]).sum(1)/weights.sum(1,keepdim=True).clamp_min(1)
        ops=self.operator(summary).reshape(len(tokens),2,3)
        nums=latent.gather(1,num_pos[...,None].expand(-1,-1,2*WIDTH))
        pointers=self.pointer(nums).masked_fill(~num_mask[...,None],-1e9)
        return {"initial":pointers[...,0],"event1":pointers[...,1],
                "event2":pointers[...,2],"op1":ops[:,0],"op2":ops[:,1],
                "answerable":self.support(summary)}


def _raw_inventory(text):
    tokens,positions,*_=tokenize(text)
    parsed=[]
    for p in positions:
        # Avoid huge literal materialization on text controlled by callers.
        raw=tokens[p].lstrip("0") or "0"
        parsed.append(int(raw) if len(raw)<=2 else None)
    return parsed


def execute_plan(arithmetic,text,plan,*,threshold=.50):
    """Execute a routed plan only via the frozen learned ordinal value head."""
    def out(status,reason,trace,answer=None):
        return dict(status=status,reason=reason,answer=answer,trace=trace,
                    learned_steps=len(trace),certificate=False)
    try:
        nums=_raw_inventory(text)
    except ValueError as e:
        return out("invalid",str(e),[])
    if not isinstance(plan,(list,tuple)) or len(plan)!=5 or any(type(x) is not int for x in plan):
        return out("invalid","expected five integer plan fields",[])
    start,op1,e1,op2,e2=plan
    if not 0<=start<len(nums) or any(x not in (-1,0,1) for x in (op1,op2)):
        return out("invalid","bad_initial_pointer_or_operator",[])
    # Absent events are explicitly -1. For compatibility, zero-op carries
    # may name an observed physical event but may never affect arithmetic.
    all_events=[e for e in (e1,e2) if e!=-1]
    if (any(not 0<=e<len(nums) for e in all_events) or start in all_events
            or len(set(all_events))!=len(all_events)
            or any(op and e==-1 for op,e in ((op1,e1),(op2,e2)))):
        return out("invalid","invalid_event_pointer_or_reuse",[])
    x=nums[start]
    if x is None or not 0<=x<=MAX_VALUE:
        return out("overflow","initial_not_in_public_arithmetic_range",[])
    dtype=arithmetic.value_affine.weight.dtype;dev=arithmetic.value_affine.weight.device
    trace=[]
    with torch.inference_mode():
        for step,(op,j) in enumerate(((op1,e1),(op2,e2))):
            if op==0:
                continue
            value=nums[j]
            if value is None or not 0<=value<=MAX_VALUE:
                return out("overflow","operand_not_in_public_arithmetic_range",trace)
            before=x
            center,scale=_center(arithmetic,torch.tensor([x,0,value],dtype=dtype,device=dev),
                                 0 if op==1 else 1)
            receipt=decode_grid(center,scale,cap=MAX_VALUE,threshold=threshold)
            trace.append(dict(step=step,pointer=j,op=op,state_before=before,
                              operand=value,latent_center=float(center),**receipt))
            if not receipt["accepted"]:
                return out(receipt["status"],receipt["reason"],trace)
            x=receipt["choice"]
            trace[-1]["state_after"]=x
    return out("ok","complete",trace,x)


# Alias preserves a named entry point for consumers preferring an explicit name.
TransferStoryModel=Model

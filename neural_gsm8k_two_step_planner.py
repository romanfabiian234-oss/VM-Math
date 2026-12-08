"""Scratch two-step GSM story router; outputs plans, never arithmetic answers."""
from __future__ import annotations

from hashlib import sha256
from itertools import product
from random import Random
import zlib

import torch
from torch import nn
from torch.nn import functional as F

from neural_transfer_story import tokenize
from neural_transfer_story_subword import pieces

WIDTH=16
VOCAB=2048
OPS=("+","-","*")
POINTERS=("initial","operand1","operand2")


def _scramble(tokens,segments,text):
    # Positions of numbers, punctuation, and token classes do not move.
    rng=Random(int.from_bytes(sha256(text.encode()).digest()[:8],"big"))
    changed=list(tokens)
    for seg in sorted(set(segments)):
        ids=[i for i,t in enumerate(tokens) if segments[i]==seg and any(c.isalpha() for c in t)]
        words=[tokens[i] for i in ids];rng.shuffle(words)
        for i,word in zip(ids,words):changed[i]=word
    return changed


def _hash(t):
    return 1+zlib.crc32(t.encode())%(VOCAB-1)


def collate(texts,arm="ordered"):
    if arm not in ("ordered","scrambled"):
        raise ValueError("arm must be ordered or scrambled")
    raw=[]
    for text in texts:
        words,nums,segs,q0,_=tokenize(text)
        if arm=="scrambled":
            words=_scramble(words,segs,text)
        raw.append((words,nums,q0))
    if not raw:raise ValueError("empty batch")
    b=len(raw);w=max(len(t) for t,_,_ in raw);n=max(1,max(len(q) for _,q,_ in raw))
    grams=[[[_hash(t) for t in pieces(word)] for word in words] for words,_,_ in raw]
    k=max(1,max(len(c) for r in grams for c in r))
    words=torch.zeros((b,w),dtype=torch.long)
    parts=torch.zeros((b,w,k),dtype=torch.long)
    mask=torch.zeros((b,w),dtype=torch.bool)
    question=torch.zeros_like(mask)
    num_pos=torch.zeros((b,n),dtype=torch.long)
    num_mask=torch.zeros((b,n),dtype=torch.bool)
    for i,(t,nums,q0) in enumerate(raw):
        l=len(t);c=len(nums)
        words[i,:l]=torch.tensor([_hash(a) for a in t]);mask[i,:l]=True
        question[i,q0:l]=True
        num_pos[i,:c]=torch.tensor(nums,dtype=torch.long);num_mask[i,:c]=True
        for j,g in enumerate(grams[i]):
            if g:parts[i,j,:len(g)]=torch.tensor(g)
    return dict(words=words,parts=parts,mask=mask,question=question,num_pos=num_pos,num_mask=num_mask)


class Model(nn.Module):
    """Matched random architecture for ordered and within-sentence shuffle."""
    def __init__(self,arm="ordered"):
        super().__init__()
        if arm not in ("ordered","scrambled"):
            raise ValueError("arm must be ordered or scrambled")
        self.arm=arm
        self.word=nn.Embedding(VOCAB,WIDTH,padding_idx=0)
        self.char=nn.Embedding(VOCAB,WIDTH,padding_idx=0)
        self.number=nn.Parameter(torch.zeros(WIDTH))
        self.encoder=nn.GRU(WIDTH+1,WIDTH,bidirectional=True,batch_first=True)
        self.pointer=nn.Sequential(nn.Linear(4*WIDTH,WIDTH),nn.Tanh(),nn.Linear(WIDTH,3))
        self.ops=nn.Sequential(nn.Linear(4*WIDTH,WIDTH),nn.Tanh(),nn.Linear(WIDTH,6))

    def forward(self,words,parts,mask,question,num_pos,num_mask):
        b,w,k=parts.shape
        sub=F.embedding_bag(parts.reshape(b*w,k),self.char.weight,mode="mean",padding_idx=0).reshape(b,w,WIDTH)
        emb=self.word(words)+sub
        positions=torch.arange(w,device=words.device)
        numeric=((num_pos[...,None]==positions)&num_mask[...,None]).any(1)
        emb=torch.where(numeric[...,None],self.number,emb)
        f=torch.cat((emb,question[...,None].to(emb.dtype)),-1)
        x=nn.utils.rnn.pack_padded_sequence(f,mask.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        y,_=self.encoder(x)
        z,_=nn.utils.rnn.pad_packed_sequence(y,batch_first=True,total_length=w)
        qa=(z*question[...,None]).sum(1)/question.sum(1,keepdim=True).clamp_min(1)
        doc=(z*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        sel=z.gather(1,num_pos[...,None].expand(-1,-1,2*WIDTH))
        ptr=self.pointer(torch.cat((sel,qa[:,None,:].expand_as(sel)),-1))
        ptr=ptr.masked_fill(~num_mask[...,None],-1e9)
        ops=self.ops(torch.cat((doc,qa),-1)).reshape(b,2,len(OPS))
        return {**{key:ptr[...,i] for i,key in enumerate(POINTERS)},
                "op1":ops[:,0],"op2":ops[:,1]}


def targets(plans):
    """Convert caller-provided TRAIN plans to loss tensors, never model input."""
    values={k:[] for k in (*POINTERS,"op1","op2")}
    for plan in plans:
        if not isinstance(plan,(tuple,list)) or len(plan)!=5:
            raise ValueError("expected five-field reasoning plan")
        i,a,j,b,k=plan
        if (a not in OPS or b not in OPS or any(type(x) is not int or x<0 for x in (i,j,k))
                or len({i,j,k})!=3):
            raise ValueError("invalid plan operators or reused numeric source")
        for key,v in zip((*POINTERS,"op1","op2"),(i,j,k,OPS.index(a),OPS.index(b))):
            values[key].append(v)
    return {key:torch.tensor(v,dtype=torch.long) for key,v in values.items()}


def choose(logits,num_count=None,*,row=0):
    """Maximum distinct pointer sum, independently learned operator labels."""
    def score(key):
        t=logits[key]
        if t.ndim==2:t=t[row]
        if t.ndim!=1 or not t.is_floating_point() or not torch.isfinite(t).all():
            raise ValueError("expected finite head logits")
        return t.detach().cpu().tolist()
    ptrs=[score(key) for key in POINTERS]
    if len({len(x) for x in ptrs})!=1:raise ValueError("pointer widths disagree")
    physical=len(ptrs[0])
    if num_count is not None:
        if type(num_count) is not int or not 0<=num_count<=physical:
            raise ValueError("invalid numeric pointer count")
        physical=num_count
    out=dict(plan=None,status="refused",reason="too_few_distinct_sources",combinations_considered=0,
             combinations_scored=0,physical_numeric_slots=physical)
    valid=[i for i in range(physical) if all(v[i]>-1e8 for v in ptrs)]
    if len(valid)<3:return out
    ords=[sorted(valid,key=lambda j:(-v[j],j))[:3] for v in ptrs]
    best=None
    # Only the best three candidates per head are required for the exact
    # optimum: any outside candidate has a feasible better/tie-preferred slot
    # among those three because at most two other pointers consume slots.
    for p in product(*ords):
        out["combinations_considered"]+=1
        if len(set(p))!=3:continue
        out["combinations_scored"]+=1
        rank=(-sum(v[j] for v,j in zip(ptrs,p)),p)
        if best is None or rank<best:best=rank
    op=[]
    for key in ("op1","op2"):
        v=score(key)
        if len(v)!=len(OPS):raise ValueError("wrong operator head size")
        op.append(OPS[max(range(len(v)),key=lambda i:(v[i],-i))])
    i,j,k=best[1]
    return {**out,"plan":[i,op[0],j,op[1],k],"status":"selected","reason":"distinct_sources"}


TwoStepPlanner=Model

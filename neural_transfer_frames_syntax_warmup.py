"""Temporary predicate-indexed dependency warmup for a scratch frame encoder."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from neural_transfer_story import WIDTH, tokenize
from neural_transfer_story_subword import collate as _collate

_BACKBONE=("embedding.","char_embedding.","number_embedding","compose.","encoder.")


@dataclass(frozen=True)
class Prepared:
    texts: tuple
    labels: tuple
    input_digest: str
    arc_assignment_digest: str
    label_presence_digest: str


def _hash(value):
    return sha256(json.dumps(value,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def _index(x):
    if x is None:
        return -1
    if type(x) is not int:
        raise ValueError("syntax locations must be exact integers or null")
    return x


def _get(row,*names):
    for name in names:
        if name in row:
            return row[name]
    return None


def prepare(rows):
    """Freeze already assigned ordered/permuted data; never actually permute."""
    if isinstance(rows,Prepared):
        return rows
    if isinstance(rows,dict):
        rows=rows["rows"]
    texts=[]; labels=[]
    for r in rows:
        text=_get(r,"text","sentence")
        p=_index(_get(r,"predicate","predicate_token","predicate_index","predicate_idx"))
        s=_index(_get(r,"subject","subject_token","subject_index","subject_idx"))
        o=_index(_get(r,"object","object_token","object_index","object_idx"))
        if not isinstance(text,str):
            raise ValueError("missing raw syntax text")
        tokens,*_=tokenize(text)
        if not 0<=p<len(tokens) or not all(-1<=j<len(tokens) for j in (s,o)):
            raise ValueError("syntax index outside physical token order")
        if s<0 and o<0:
            raise ValueError("no annotated subject/object")
        if p in (s,o) or (s>=0 and s==o):
            raise ValueError("dependency pointers must not reuse a token")
        texts.append(text);labels.append((p,s,o))
    if not texts:
        raise ValueError("empty warmup dataset")
    return Prepared(tuple(texts),tuple(labels),_hash(list(zip(texts,[p for p,s,o in labels]))),
                    _hash(labels),_hash([(s>=0,o>=0) for p,s,o in labels]))


def _encode(model, batch):
    x=batch["tokens"];n=batch["num_pos"]; nm=batch["num_mask"]; tm=batch["token_mask"]
    sg=batch["segment"]; qm=batch["question_mask"]; qe=batch["question_equal"]
    sub=batch["subwords"]
    emb=model.embedding(x)
    b,w,k=sub.shape
    char=F.embedding_bag(sub.reshape(b*w,k),model.char_embedding.weight,
                         mode="mean",padding_idx=0).reshape(b,w,WIDTH)
    coords=torch.arange(w,device=x.device)
    numeric=((n[...,None]==coords)&nm[...,None]).any(1)
    emb=torch.where(numeric[...,None],model.number_embedding,emb+char)
    qweight=qm.to(emb.dtype)
    question=(emb*qweight[...,None]).sum(1)/qweight.sum(1,keepdim=True).clamp_min(1)
    same=(sg[...,None]==sg[:,None,:])&tm[:,None,:]
    weights=same.to(emb.dtype)
    clause=torch.bmm(weights,emb)/weights.sum(-1,keepdim=True).clamp_min(1)
    features=torch.cat((emb,clause,question[:,None,:].expand_as(emb),
                        qe[...,None].to(emb.dtype),qweight[...,None]),-1)
    h=model.compose(features).tanh()
    p=nn.utils.rnn.pack_padded_sequence(h,tm.sum(1).cpu(),batch_first=True,enforce_sorted=False)
    p,_=model.encoder(p)
    z,_=nn.utils.rnn.pad_packed_sequence(p,batch_first=True,total_length=w)
    return z


def _state_digest(named):
    d=sha256()
    for n,p in named:
        d.update(n.encode());d.update(b"\0"); x=p.detach().cpu().contiguous()
        d.update(str(x.dtype).encode());d.update(str(tuple(x.shape)).encode())
        d.update(x.numpy().tobytes())
    return d.hexdigest()


class _Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.query=nn.ModuleList(nn.Linear(2*WIDTH,WIDTH,bias=False) for _ in range(2))
        self.keys=nn.ModuleList(nn.Linear(2*WIDTH,WIDTH,bias=False) for _ in range(2))

    def forward(self,z,predicate,token_mask):
        pos=torch.arange(len(z),device=z.device)
        pt=z[pos,predicate]
        mask=token_mask.clone();mask[pos,predicate]=False
        out=[(q(pt)[:,None,:]*k(z)).sum(-1)/(WIDTH**.5)
             for q,k in zip(self.query,self.keys)]
        return torch.stack(out,dim=1).masked_fill(~mask[:,None,:],-1e9)


def warmup(model, prepared, *, arm, seed, steps=650, batch_size=32, lr=.002):
    """Mutate only named frame backbone tensors under matched annotation controls."""
    if arm not in ("ordered","permuted"):
        raise ValueError("arm must be ordered or permuted")
    if (type(steps) is not int or not 1<=steps<=1500
            or type(batch_size) is not int or not 1<=batch_size<=64):
        raise ValueError("requested warmup exceeds bounded budget")
    t0,c0=perf_counter(),process_time()
    data=prepare(prepared)
    params=[(n,p) for n,p in model.named_parameters() if n.startswith(_BACKBONE)]
    fixed=[(n,p) for n,p in model.named_parameters() if not n.startswith(_BACKBONE)]
    if not params or not fixed:
        raise ValueError("expected participant-frame backbone and untouched downstream heads")
    device=model.embedding.weight.device
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head=_Head().to(device)
    head_start=_state_digest(head.named_parameters())
    fixed_before=_state_digest(fixed)
    before=_state_digest(params)
    opt=torch.optim.AdamW([p for _,p in params]+list(head.parameters()),lr=lr)
    rng=np.random.default_rng(seed)
    draws=sha256();losses=[];hits=[0,0];total=[0,0]
    for _ in range(steps):
        ix=rng.integers(len(data.texts),size=batch_size,dtype=np.int64)
        draws.update(ix.astype("<i8",copy=False).tobytes())
        batch={k:v.to(device) for k,v in _collate([data.texts[j] for j in ix],arm="shared").items()}
        labels=torch.tensor([data.labels[j] for j in ix],device=device)
        z=_encode(model,batch)
        logits=head(z,labels[:,0],batch["token_mask"])
        target=labels[:,1:]
        valid=target>=0
        loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),target.flatten(),
                             ignore_index=-1,reduction="sum")/valid.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        pred=logits.detach().argmax(-1)
        for j in (0,1):
            hits[j]+=int((valid[:,j]&(target[:,j]==pred[:,j])).sum())
            total[j]+=int(valid[:,j].sum())
        losses.append(float(loss.detach()))
    opt.zero_grad(set_to_none=True)
    if _state_digest(fixed)!=fixed_before:
        raise RuntimeError("unexpected downstream mutation")
    return {"arm":arm,"steps":steps,"batch_size":batch_size,"seed":seed,
            "rows":len(data.texts),"input_digest":data.input_digest,
            "arc_assignment_digest":data.arc_assignment_digest,
            "label_presence_digest":data.label_presence_digest,
            "draw_digest":draws.hexdigest(),"initial_temporary_head_digest":head_start,
            "initial_backbone_digest":before,"final_backbone_digest":_state_digest(params),
            "untouched_downstream_digest":fixed_before,
            "first_loss":losses[0],"last_loss":losses[-1],"mean_loss":sum(losses)/len(losses),
            "online_subject_hits":hits[0],"online_subject_count":total[0],
            "online_object_hits":hits[1],"online_object_count":total[1],
            "wall_seconds":perf_counter()-t0,"cpu_seconds":process_time()-c0,
            "trained_backbone":[n for n,p in params]}

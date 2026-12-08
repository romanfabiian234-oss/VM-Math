"""Matched scratch lexical-context warmup; consumes raw GSM8K TRAIN questions."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time
import zlib

import numpy as np
import torch
from torch.nn import functional as F

from neural_transfer_story import TOKEN, VOCAB
from neural_transfer_story_subword import piece_ids, SUBWORD_VOCAB

WINDOW=2
WORD_CAP=500_000
NEGATIVES=8


@dataclass(frozen=True)
class Prepared:
    word_ids: np.ndarray
    char_ids: np.ndarray
    centers: np.ndarray
    snippets: np.ndarray
    permutation: np.ndarray
    source_digest: str
    centers_digest: str
    snippets_digest: str
    permutation_digest: str
    source_rows: int
    singleton_snippet_groups: int
    changed_snippet_assignments: int


def _digest(x):
    return sha256(np.asarray(x,dtype="<i8").tobytes()).hexdigest()


def _questions(source,expected_sha256):
    if isinstance(source,(str,Path)):
        p=Path(source); raw=p.read_bytes()
        if expected_sha256 is not None and sha256(raw).hexdigest()!=expected_sha256:
            raise ValueError("source digest mismatch")
        if p.suffix.lower()==".jsonl":
            data=[json.loads(s) for s in raw.splitlines() if s.strip()]
        else:
            data=json.loads(raw)
            if isinstance(data,dict):
                data=data.get("questions",data.get("rows"))
    else:
        if expected_sha256 is not None:
            raise ValueError("expected_sha256 requires a raw file path")
        data=source
    for r in data:
        # Never inspect answers, labels or other fields.
        q=r if isinstance(r,str) else r["question"]
        if not isinstance(q,str):
            raise ValueError("question must be a string")
        yield q


def prepare(source, *, seed=1701, expected_sha256=None):
    """Freeze a common lexical corpus and exact within-length derangement."""
    words={"":0}
    centers=[]
    snippets=[]
    digest=sha256(); nrows=0
    for raw in _questions(source,expected_sha256):
        # Same lexical regex and hash IDs as matched supervised V4.
        tokens=[m.group() for m in TOKEN.finditer(raw.lower()) if m.group()[0].isalpha()]
        if not tokens:
            continue
        digest.update(raw.encode());digest.update(b"\0");nrows+=1
        z=[words.setdefault(t,len(words)) for t in tokens]
        for k,w in enumerate(z):
            ns=[z[j] for j in range(max(0,k-WINDOW),min(len(z),k+WINDOW+1))
                if j!=k and z[j]!=w]
            if ns:
                centers.append(w)
                snippets.append(ns+[0]*(2*WINDOW-len(ns)))
        if len(centers)>WORD_CAP:
            raise ValueError("warmup corpus exceeds bounded window budget")
    if not centers:
        raise ValueError("empty warmup context corpus")
    ctx=np.asarray(snippets,dtype=np.int64)
    lens=(ctx!=0).sum(1)
    perm=np.arange(len(ctx),dtype=np.int64)
    rng=np.random.default_rng(seed)
    singleton_groups=0
    for n in range(1,2*WINDOW+1):
        group=np.flatnonzero(lens==n)
        if len(group)>1:
            randomized=rng.permutation(group)
            perm[randomized]=np.roll(randomized,1)
        elif len(group):
            singleton_groups+=1
    assert np.array_equal(np.sort(perm),np.arange(len(ctx))) and np.array_equal(lens,lens[perm])
    word_ids=np.zeros(len(words),dtype=np.int64)
    samples=[piece_ids(t,"shared") for t in words]
    char_ids=np.zeros((len(words),max(1,max(map(len,samples)))),dtype=np.int64)
    for (word,id0),pcs in zip(words.items(),samples):
        if id0:
            word_ids[id0]=1+zlib.crc32(word.encode())%(VOCAB-1)
            char_ids[id0,:len(pcs)]=pcs
    ctr=np.asarray(centers,dtype=np.int64)
    changed=int(np.count_nonzero(np.any(ctx!=ctx[perm],axis=1)))
    if not changed:
        raise ValueError("matched shuffle cannot change any contexts")
    for a in (word_ids,char_ids,ctr,ctx,perm):
        a.setflags(write=False)
    return Prepared(word_ids,char_ids,ctr,ctx,perm,digest.hexdigest(),_digest(ctr),
                    _digest(ctx),_digest(perm),nrows,singleton_groups,changed)


def warmup(model, prepared, *, arm, seed, steps=1200, batch_size=48, lr=.002):
    """Train only V4 word/char tensors, then hand the same model to supervised fit."""
    if arm not in ("context","shuffled"):
        raise ValueError("unknown warmup arm")
    if getattr(model,"arm",None)!="shared":
        raise ValueError("warmup expects V4 shared-character model in both arms")
    if (type(steps) is not int or not 1<=steps<=2400
            or type(batch_size) is not int or not 1<=batch_size<=96):
        raise ValueError("warmup budget outside policy")
    if model.embedding.num_embeddings!=VOCAB or model.char_embedding.num_embeddings!=SUBWORD_VOCAB:
        raise ValueError("incompatible embedding basis")
    start,cpu=perf_counter(),process_time()
    device=model.embedding.weight.device
    optimizer=torch.optim.AdamW([model.embedding.weight,model.char_embedding.weight],lr=lr)
    word_ids=torch.tensor(prepared.word_ids,device=device)
    char_ids=torch.tensor(prepared.char_ids,device=device)
    rng=np.random.default_rng(seed)
    draws=sha256()
    sampled_context_counts=0
    repeated_word_masks=0
    losses=[]
    corpus_size=len(prepared.centers)

    def embed(ids):
        shape=ids.shape
        char=char_ids[ids].flatten(0,-2)
        grams=F.embedding_bag(char,model.char_embedding.weight,
                              mode="mean",padding_idx=0)
        return model.embedding(word_ids[ids])+grams.reshape(*shape,-1)

    for step in range(steps):
        ix=rng.integers(corpus_size,size=batch_size,dtype=np.int64)
        neg_ix=rng.integers(corpus_size,size=(batch_size,NEGATIVES),dtype=np.int64)
        draws.update(ix.astype("<i8",copy=False).tobytes())
        draws.update(neg_ix.astype("<i8",copy=False).tobytes())
        ids=prepared.centers[ix]
        neg=prepared.centers[neg_ix]
        snips=prepared.snippets[ix if arm=="context" else prepared.permutation[ix]]
        # Source windows remove self-context on construction. A permuted
        # window can coincidentally repeat its new center; mask that leak
        # without changing the predefined assignment or comparing held data.
        repeated=(snips==ids[:,None])
        ctx_present=(snips!=0)&~repeated
        sampled_context_counts+=int(ctx_present.sum())
        repeated_word_masks+=int(repeated.sum())
        src=torch.as_tensor(snips,device=device)
        candidates=torch.as_tensor(np.column_stack((ids,neg)),device=device)
        wgt=torch.as_tensor(ctx_present,device=device)
        cv=embed(src)
        cv=F.normalize((cv*wgt[...,None]).sum(1),dim=-1,eps=1e-8)
        tv=F.normalize(embed(candidates),dim=-1,eps=1e-8)
        scores=(tv*cv[:,None,:]).sum(-1)*8.
        identical=torch.as_tensor(neg==ids[:,None],device=device)
        scores=scores.masked_fill(torch.cat([torch.zeros_like(identical[:,:1]),identical],dim=1),-1e4)
        ce=-scores.log_softmax(-1)[:,0]
        v=wgt.any(1)
        loss=(ce*v).sum()/v.sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        losses.append(float(loss.detach()))
    return {"arm":arm,"steps":steps,"batch_size":batch_size,"negatives":NEGATIVES,
            "draw_digest":draws.hexdigest(),"raw_question_digest":prepared.source_digest,
            "centers_digest":prepared.centers_digest,"snippet_multiset_digest":prepared.snippets_digest,
            "context_permutation_digest":prepared.permutation_digest,"source_rows":prepared.source_rows,
            "windows":corpus_size,"permutation_changed_snippet_count":prepared.changed_snippet_assignments,
            "singleton_snippet_groups":prepared.singleton_snippet_groups,
            "cardinalities_before_self_context_mask_matched":True,
            "repeated_center_contexts_masked":repeated_word_masks,
            "effective_context_terms_sampled":sampled_context_counts,
            "mean_loss":sum(losses)/len(losses),"first_loss":losses[0],"last_loss":losses[-1],
            "trainable_tensors":["embedding.weight","char_embedding.weight"],
            "wall_seconds":perf_counter()-start,"cpu_seconds":process_time()-cpu}

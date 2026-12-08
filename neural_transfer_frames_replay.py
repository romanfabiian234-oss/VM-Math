"""Matched step-addressable semantic endpoint replay for the real frame router."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np
import torch

from neural_transfer_frames_semantic_warmup import Prepared,_marginal,_mask,prepare
from neural_transfer_story import tokenize
from neural_transfer_story_frames import collate
from vm_transfer_atomic_semantic_data import atomic_rows


@dataclass(frozen=True)
class PairedReplay:
    data: Prepared
    parents: tuple
    parent_map_digest: str


def prepare_replay(seed, *, parents=1536):
    """Freeze fresh original replay TRAIN rows; fail closed on lexical imbalance."""
    if type(seed) is not int or seed<0 or type(parents) is not int or not 1<=parents<=1536:
        raise ValueError("invalid replay generator budget")
    rows=atomic_rows(seed,parents=parents,split="train")
    data=prepare(rows)
    if not data.per_head_lexical_marginals_matched:
        raise ValueError("aligned/swapped full-corpus lexical marginals differ")
    if len(rows)!=2*parents:
        raise ValueError("expected exactly two rows per parent")
    seen=set(); pairs=[]
    for i in range(0,len(rows),2):
        parent=rows[i]["parent"]
        if (parent in seen or rows[i+1]["parent"]!=parent
                or rows[i]["id"]==rows[i+1]["id"]):
            raise ValueError("atom data do not preserve adjacent sibling order")
        seen.add(parent);pairs.append((i,i+1))
        aligned=[Counter(),Counter()];swapped=[Counter(),Counter()]
        for j in (i,i+1):
            words=tokenize(data.texts[j])[0]
            for _,source,target in data.labels[j][1]:
                for k,labels in enumerate((source,target)):
                    aligned[k].update(words[t] for t in labels)
                for k,labels in enumerate((target,source) if source and target else (source,target)):
                    swapped[k].update(words[t] for t in labels)
        if aligned!=swapped:
            raise ValueError("realized-batch marginal control would fail for parent")
    digest=sha256(json.dumps([(rows[i]["parent"],i,j) for i,j in pairs],
                            separators=(",",":")).encode()).hexdigest()
    return PairedReplay(data,tuple(pairs),digest)


def replay_loss(model,prepared,seed,step,arm,batch_size=16):
    """Same step+seed draws in both arms; no optimizer or arithmetic labels."""
    if arm not in ("aligned","swapped"):
        raise ValueError("arm must be aligned or swapped")
    if (type(seed) is not int or seed<0 or type(step) is not int or step<0
            or type(batch_size) is not int or not 2<=batch_size<=64 or batch_size%2):
        raise ValueError("invalid replay batch budget")
    if not isinstance(prepared,PairedReplay) or not prepared.data.per_head_lexical_marginals_matched:
        raise ValueError("use validated matched prepare_replay corpus")
    rng=np.random.default_rng(np.random.SeedSequence([seed,step,0xA1B459]))
    rows=prepared.data
    parent_draw=rng.integers(len(prepared.parents),size=batch_size//2,dtype=np.int64)
    draw=np.asarray([j for i in parent_draw for j in prepared.parents[i]],dtype=np.int64)
    device=model.embedding.weight.device
    text=[rows.texts[j] for j in draw]
    inp={k:v.to(device) for k,v in collate(text).items()}
    out=model(**inp)
    heads=[out["query_logits"],out["source_logits"],out["target_logits"]]
    masks=[_mask(h,h.shape[-1]) for h in heads]
    possible_swaps=0
    for row,j in enumerate(draw):
        query,frames=rows.labels[j]
        if query:
            masks[0][row,list(query)]=True
        for i,s,t in frames:
            if s and t and s!=t:
                possible_swaps+=1
                if arm=="swapped":
                    s,t=t,s
            if s:
                masks[1][row,i,list(s)]=True
            if t:
                masks[2][row,i,list(t)]=True
    parts=[_marginal(h,m) for h,m in zip(heads,masks)]
    loss=sum(l for l,_,_ in parts)/max(1,sum(c for _,_,c in parts))
    metrics={"arm":arm,"seed":seed,"step":step,"batch_size":batch_size,
             "loss":float(loss.detach()),
             "draw_digest":sha256(draw.astype("<i8",copy=False).tobytes()).hexdigest(),
             "parent_draw_digest":sha256(parent_draw.astype("<i8",copy=False).tobytes()).hexdigest(),
             "parent_map_digest":prepared.parent_map_digest,"sampled_parents":len(parent_draw),
             "realized_batch_per_head_lexical_marginals_matched":True,
             "input_digest":rows.input_digest,
             "aligned_atom_label_digest":rows.label_digest,
             "paired_swappable_frames":possible_swaps,
             "sampled_frame_swaps":possible_swaps if arm=="swapped" else 0,
             "per_head_lexical_marginals_matched":True,
             "aligned_lexical_marginal_digest":rows.token_label_marginal_digests[0],
             "swapped_lexical_marginal_digest":rows.token_label_marginal_digests[1],
             **{key:int(value) for name,(_,ok,n) in zip(("query","source","target"),parts)
                for key,value in ((name+"_hit",ok),(name+"_count",n))}}
    return loss,metrics

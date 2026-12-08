"""Warm up the real participant-frame heads on original atom annotations."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter, process_time
import json

import numpy as np
import torch

from neural_transfer_frames_syntax_warmup import _state_digest
from neural_transfer_story import tokenize
from neural_transfer_story_frames import collate


@dataclass(frozen=True)
class Prepared:
    texts: tuple
    labels: tuple
    input_digest: str
    label_digest: str
    changed_pairs: int
    row_counts: tuple
    token_label_marginal_digests: tuple
    per_head_lexical_marginals_matched: bool


def _digest(x):
    return sha256(json.dumps(x,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def _val(d,*keys):
    return next((d[k] for k in keys if k in d),None)


def _indices(x):
    if x is None or x==-1:
        return ()
    if type(x) is int:
        return (x,)
    if not isinstance(x,(list,tuple)) or any(type(i) is not int for i in x):
        raise ValueError("expected raw physical token index set")
    return tuple(sorted(set(x)))


def _frames(d):
    events=_val(d,"frames","events","event_labels","event_frames","endpoints")
    if events is not None:
        return events
    def indexed(keys):
        x=_val(d,*keys)
        if isinstance(x,dict):
            return {int(k):v for k,v in x.items()}
        if isinstance(x,(tuple,list)):
            return dict(enumerate(x))
        return {}
    a=indexed(("source_mentions","source_tokens","source_by_number","source"))
    b=indexed(("target_mentions","target_tokens","recipient_by_number","target","recipient"))
    return [{"number":i,"source":a.get(i),"target":b.get(i)} for i in sorted(set(a)|set(b))]


def prepare(rows):
    """Freeze original rows; controls derive only paired endpoint swaps here."""
    if isinstance(rows,Prepared):
        return rows
    if isinstance(rows,dict):
        rows=rows["rows"]
    texts=[];labels=[];swaps=0;query_total=source_total=target_total=0
    original=[Counter(),Counter()]; alternate=[Counter(),Counter()]
    for r in rows:
        text=_val(r,"text","raw_text","story_text")
        if not isinstance(text,str):
            raise ValueError("missing public text")
        tokens,numbers,_,q0,_=tokenize(text)
        eligible={i for i,t in enumerate(tokens[:q0]) if any(c.isalpha() for c in t)}
        def checked(x):
            a=_indices(x)
            if any(j not in eligible for j in a):
                raise ValueError("actor annotation outside story token candidates")
            return a
        target_record=r.get("frame_targets",r)
        q=checked(_val(target_record,"question","query_mentions","query_actor_tokens","query_tokens","query_actor_indices",
                       "query_actor_positions","query_allowed","query_actor","query"))
        evs=[]
        for e in _frames(target_record):
            if not isinstance(e,dict):
                raise ValueError("event annotations must be records")
            i=_val(e,"number","number_index","num_idx","number_idx","numeral_index",
                   "numeric_index","event_num_idx","num","num_pointer")
            s=checked(_val(e,"source","source_indices","source_tokens","source_mentions",
                           "donor","donor_tokens","donor_mentions"))
            t=checked(_val(e,"target","target_indices","target_tokens","target_mentions",
                           "recipient","recipient_tokens","recipient_mentions"))
            if type(i) is not int or not 0<=i<len(numbers):
                raise ValueError("event index outside physical decimal pointers")
            if s or t:
                evs.append((i,s,t))
                source_total+=bool(s);target_total+=bool(t)
                swaps+=bool(s and t and s!=t)
                for k,a in enumerate((s,t)):
                    original[k].update(tokens[j] for j in a)
                for k,a in enumerate((t,s) if s and t else (s,t)):
                    alternate[k].update(tokens[j] for j in a)
        if not q and not evs:
            raise ValueError("atom row has no labels")
        if len({i for i,s,t in evs})!=len(evs):
            raise ValueError("duplicate number frames")
        texts.append(text);labels.append((q,tuple(evs)));query_total+=bool(q)
    if not texts or not swaps:
        raise ValueError("need nonempty genuine paired atom supervision for contrast")
    return Prepared(tuple(texts),tuple(labels),_digest(texts),_digest(labels),swaps,
                    (query_total,source_total,target_total),
                    tuple(_digest([sorted(counter.items()) for counter in arms])
                          for arms in (original,alternate)), original==alternate)


def _mask(tensor,length):
    return torch.zeros((*tensor.shape[:-1],length),dtype=torch.bool,device=tensor.device)


def _marginal(logits,mask):
    active=mask.any(-1)
    sel=logits[active]
    allowed=mask[active]
    if not sel.numel():
        return torch.zeros((),device=logits.device),0,0
    lp=sel.log_softmax(dim=-1)
    term=-lp.masked_fill(~allowed,-1e9).logsumexp(-1)
    ok=allowed.gather(-1,sel.argmax(-1,keepdim=True)).sum()
    return term.sum(),int(ok),int(active.sum())


def warmup(model, prepared, *, arm, seed, steps=700, batch_size=32, lr=.002):
    """Update the genuine frame heads/backbone, leaving downstream heads intact."""
    if arm not in ("aligned","swapped"):
        raise ValueError("arm must be aligned or swapped")
    if (type(steps) is not int or not 1<=steps<=1500
            or type(batch_size) is not int or not 1<=batch_size<=64):
        raise ValueError("warmup budget outside bounds")
    data=prepare(prepared)
    t0,c0=perf_counter(),process_time()
    device=model.embedding.weight.device
    params=[(n,p) for n,p in model.named_parameters() if not n.startswith(("roles.","support."))]
    fixed=[(n,p) for n,p in model.named_parameters() if n.startswith(("roles.","support."))]
    if not params or not fixed:
        raise ValueError("expected frame router parameters")
    fixed0=_state_digest(fixed); initial=_state_digest(params)
    optimizer=torch.optim.AdamW([p for n,p in params],lr=lr)
    rng=np.random.default_rng(seed)
    losses=[]; totals=[0,0,0]; hits=[0,0,0]; swaps=0; draws=sha256()
    for _ in range(steps):
        index=rng.integers(len(data.texts),size=batch_size,dtype=np.int64)
        draws.update(index.astype("<i8",copy=False).tobytes())
        batch={k:v.to(device) for k,v in collate([data.texts[j] for j in index]).items()}
        out=model(**batch)
        heads=[out["query_logits"],out["source_logits"],out["target_logits"]]
        masks=[_mask(h,h.shape[-1]) for h in heads]
        for row,j in enumerate(index):
            query,frames=data.labels[j]
            if query:
                masks[0][row,list(query)]=True
            for i,s,t in frames:
                if arm=="swapped" and s and t:
                    swaps+=s!=t
                    s,t=t,s
                if s:
                    masks[1][row,i,list(s)]=True
                if t:
                    masks[2][row,i,list(t)]=True
        results=[_marginal(h,m) for h,m in zip(heads,masks)]
        loss=sum(a for a,_,_ in results)/max(1,sum(c for _,_,c in results))
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        losses.append(float(loss.detach()))
        for k,(_,a,b) in enumerate(results):
            hits[k]+=a;totals[k]+=b
    optimizer.zero_grad(set_to_none=True)
    if _state_digest(fixed)!=fixed0:
        raise RuntimeError("downstream head mutation")
    return {"arm":arm,"steps":steps,"batch_size":batch_size,"seed":seed,
            "rows":len(data.texts),"input_digest":data.input_digest,
            "aligned_atom_label_digest":data.label_digest,"draw_digest":draws.hexdigest(),
            "initial_frame_backbone_digest":initial,"final_frame_backbone_digest":_state_digest(params),
            "downstream_head_digest":fixed0,"paired_swappable_frames":data.changed_pairs,
            "sampled_frame_swaps":swaps,"source_label_counts_preserved":True,
            "endpoint_combined_token_sets_preserved":True,
            "aligned_lexical_marginal_digest":data.token_label_marginal_digests[0],
            "swapped_lexical_marginal_digest":data.token_label_marginal_digests[1],
            "per_head_lexical_marginals_matched":data.per_head_lexical_marginals_matched,
            "query_label_rows":data.row_counts[0],"source_label_frames":data.row_counts[1],
            "target_label_frames":data.row_counts[2],"online_query_hit":hits[0],
            "online_query_count":totals[0],"online_source_hit":hits[1],"online_source_count":totals[1],
            "online_target_hit":hits[2],"online_target_count":totals[2],"first_loss":losses[0],
            "last_loss":losses[-1],"mean_loss":sum(losses)/len(losses),
            "wall_seconds":perf_counter()-t0,"cpu_seconds":process_time()-c0}

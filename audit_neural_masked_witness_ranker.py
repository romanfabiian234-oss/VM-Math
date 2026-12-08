"""Matched exact-first-witness audit: rank only orders, never proves or prunes."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from math import log
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_neural_masked_polynomial import exact_vectors,load_panel,smoke_rows
from learned_masked_polynomial_witness import first_witness
from train_neural_masked_polynomial_ranker import (
    load_ranker,parse_rank_skeleton,rank_candidates,
)
from train_value_support_verifier import atom
from vm_masked_polynomial_training_data import training_rows


def context(skeleton):
    nodes,slots=parse_rank_skeleton(skeleton)
    parents={}
    level={len(nodes)-1:0}
    for j,(k,_,l,r) in enumerate(nodes):
        if l>=0:
            parents[l]=(j,0);parents[r]=(j,1)
    for j in range(len(nodes)-2,-1,-1):
        level[j]=level[parents[j][0]]+1
    return [
        (level[x],nodes[nodes[x][2]][0],nodes[nodes[x][3]][0],
         nodes[parents[x][0]][0] if x in parents else -1,
         parents[x][1] if x in parents else -1)
        for x in slots
    ]


class Prior:
    """Strong cheap frequencies learned from the same independent training labels."""
    def __init__(self,rows):
        self.local=defaultdict(Counter)
        self.back=Counter();self.pairs=defaultdict(Counter)
        for r in rows:
            c=context(r["skeleton"])
            for v in r["answers"]:
                for k,(s,op) in enumerate(zip(c,v,strict=True)):
                    self.local[s][op]+=1;self.back[op]+=1
                    for j in range(k):
                        self.pairs[(c[j],s)][v[j],op]+=1

    def order(self,row,space):
        ctx=context(row["skeleton"])
        def score(v):
            out=0.
            for j,op in enumerate(v):
                cnt=self.local[ctx[j]]
                out+=log(1+cnt[op]+0.002*self.back[op])-log(3+cnt.total()+0.002*self.back.total())
                for i in range(j):
                    cnt=self.pairs[ctx[i],ctx[j]]
                    if cnt:
                        out+=0.25*(log(1+cnt[v[i],op])-log(9+cnt.total()))
            return out
        return [list(x) for x in sorted(space,key=score,reverse=True)]


def main(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    _,backend,routes,*_=load_stack(a.stack,a.seed)
    rows,seal,cap=load_panel(a.panel)
    if a.smoke:
        rows=[r for r in smoke_rows() if r["id"]=="toy-ambiguous"]
    trained=training_rows(a.seed)
    if max(len(context(r["skeleton"])) for r in trained)!=4:
        raise ValueError("training unexpectedly includes OOD mask length")
    train_digest=sha256(json.dumps(trained,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    prior=Prior(trained)
    model=None
    if a.ranker is not None:
        from hashlib import sha256 as digest
        if not a.expect_ranker_sha or digest(a.ranker.read_bytes()).hexdigest()!=a.expect_ranker_sha:
            raise ValueError("ranker is not the sealed expected model")
        model,meta=load_ranker(a.ranker)
        if meta["seed"]!=a.seed or meta["training_sha256"]!=train_digest:
            raise ValueError("incorrect learned policy lineage")
    if a.phase=="diagnostic":
        if model is not None:
            raise ValueError("oracle order is scope-isolated and never uses a fitted model")
        modes=("packed_first","frequency_probe","oracle_probe")
    elif a.phase=="ranked":
        if model is None:
            raise ValueError("ranked benchmark requires a frozen training artifact")
        modes=("packed_first","frequency_probe","ranked","shuffled")
    else:
        modes=("lex","frequency") if model is None else ("lex","frequency","ranked","shuffled")
    totals={g:{m:Counter() for m in modes} for g in ("has_witness","none")}
    details=[];t=process_time()
    for j,row in enumerate(rows):
        g,vectors=exact_vectors(row)
        if g!=row["status"] or sorted(vectors)!=sorted(row["answers"]):
            raise ValueError("independent witness labels disagree")
        size=len(context(row["skeleton"]))
        space=list(product(row["choices"],repeat=size))
        key="has_witness" if vectors else "none"
        here={}
        for name in modes[j%len(modes):]+modes[:j%len(modes)]:
            s=perf_counter()
            if name in ("lex","packed_first"):

                ordered=[list(v) for v in space]
            elif name in ("frequency","frequency_probe"):
                ordered=prior.order(row,space)
            else:
                if name=="oracle_probe":
                    # This intentionally sees labels: capacity diagnostic only,
                    # never a learned performance result or deployment mode.
                    seen_truth={tuple(q) for q in vectors}
                    top=[list(v) for v in space if v in seen_truth][:1]
                    prefix=(top+[list(v) for v in space if v not in seen_truth])[:8] if top else []
                elif name=="shuffled":
                    choices=space.copy()
                    r=Random(int.from_bytes(sha256((row["id"]+f":{a.seed}").encode()).digest()[:8],"big"))
                    r.shuffle(choices)
                    prefix=[list(v) for v in choices[:8]]
                else:
                    prefix=rank_candidates(model,row["skeleton"],row["choices"],row["observations"],limit=8)
                seen={tuple(v) for v in prefix}
                ordered=prefix+[v for v in prior.order(row,space) if tuple(v) not in seen]
            rank_seconds=perf_counter()-s
            if a.phase in ("ranked","diagnostic"):
                # Preserve one strong large-batch comparison even when its
                # lane count is higher. Ranked and matched probe suffixes
                # share exactly the same large, no-repeat fallback.
                first_tier=None if name=="packed_first" else 8
                if name=="oracle_probe" and not vectors:
                    first_tier=None
                z=first_witness(row,backend,routes,ordered,batch_size=243,first_batch_size=first_tier,max_masks=cap)
            else:
                z=first_witness(row,backend,routes,ordered,batch_size=8,max_masks=cap)
            seconds=perf_counter()-s;w=z.get("witness")
            if z["status"] not in ("witness","none","refused"):
                raise ValueError("first-witness module exceeds authorized claim types")
            if z["status"]=="witness" and (not isinstance(w,(tuple,list)) or list(w) not in vectors):
                raise ValueError("an unverified vector was advertised")
            if z["status"]!="witness" and w is not None:
                raise ValueError("unproved partial witness was exposed")
            if z["status"]=="none" and vectors:
                raise ValueError("false completeness claim")
            status=z["status"]
            good=status==("witness" if vectors else "none")
            v=totals[key][name]
            v.update(n=1,exact=good,wall_seconds=seconds,ranking_seconds=rank_seconds,refused=status=="refused")
            for k,x in z["proof"].items():
                if type(x) is int:
                    v[k]+=x
            here[name]=dict(status=status,verified_witness=w,reason=z["reason"],seconds=seconds,
                            ranking_seconds=rank_seconds,proof=z["proof"],exact=good)
        details.append(dict(id=row["id"],family=row.get("family"),truth=g,modes=here))
        print(row["id"],g,*(here[k]["status"] for k in modes),flush=True)
    out=dict(seed=a.seed,panel=a.panel,fixture_sha256=seal,training_sha256=train_digest,
             ranker_sha256=a.expect_ranker_sha,smoke=a.smoke,phase=a.phase,results=totals,details=details,
             cpu_seconds=process_time()-t,task="witness only; no uniqueness")
    atom(a.out,out)
    if a.smoke and not all(z["exact"]==z["n"] for t in totals.values() for z in t.values()):
        raise ValueError("first-witness synthetic CLI check failed")
    print(json.dumps(dict(results=totals)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",choices=("held","sparse5"),default="sparse5")
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--phase",choices=("small_batches","diagnostic","ranked"),default="small_batches")
    p.add_argument("--ranker",type=Path)
    p.add_argument("--expect-ranker-sha")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())

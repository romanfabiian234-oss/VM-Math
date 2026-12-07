"""Dev-only MathQA alignment audit: inspect source-number roles without viewing test rows."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import resource
import time

import numpy as np

from mathqa_program import features, words
from mathqa_verified import compile_program, ingest, numbers, structural_groups, verify

STOP = frozenset("the a an is are of to was and or in with on has have had be at for".split())


def role_windows(question):
    tokens = words(question)
    out=[]
    for i,t in enumerate(tokens):
        if not t.startswith("@"):
            continue
        features=Counter()
        for j in range(max(0,i-4),min(len(tokens),i+5)):
            w=tokens[j]
            if j==i or w in STOP or w.startswith("@"):
                continue
            side="L" if j<i else "R"
            features[side+":"+w]+=5-abs(i-j)
            features[w]+=2
        out.append(features)
    return out


def cosine(a,b):
    norm=(sum(x*x for x in a.values())*sum(y*y for y in b.values()))**0.5
    return sum(x*b[k] for k,x in a.items())/norm if norm else 0.


def assign(source,target):
    n=len(source)
    if n!=len(target) or n>10 or n<2:
        return tuple(range(n))
    base=[[cosine(a,b) for b in target] for a in source]
    mat=[[round(1000*score)-30*abs(i-j) for j,score in enumerate(row)] for i,row in enumerate(base)]
    @lru_cache(None)
    def dp(i,mask):
        if i==n:
            return 0,()
        best=None
        for j in range(n):
            if not mask & (1<<j):
                score,path=dp(i+1,mask | (1<<j))
                cand=score+mat[i][j],(j,)+path
                if best is None or cand[0]>best[0]:
                    best=cand
        return best
    best,mapping=dp(0,0)
    # A small fixed margin prevents changing a mapping on near-ties.
    return mapping if best-sum(mat[i][i] for i in range(n))>=150 else tuple(range(n))


def remap(code,mapping):
    parts=[]
    for op,args in code:
        tokens=["const_"+v if tag=="C" else f"n{mapping[v]}" if tag=="n" else f"#{v}"
                for tag,v in args]
        parts.append(f"{op}({','.join(tokens)})")
    return "|".join(parts)


def skeleton(code):
    # Oracle for diagnosis only: known operations, argument types, and register graph.
    # Identity of the source number and values of constants are omitted.
    return tuple((op, tuple((t,v if t=="#" else None) for t,v in args)) for op,args in code)


def execute(form,nums):
    if form is None:
        return None
    try:
        return compile_program(form,nums)[0]
    except (ArithmeticError,ValueError):
        return None


def answer(form,nums,gold):
    q=execute(form,nums)
    return "abstained" if q is None else "right" if q==gold else "wrong"


def verified_train_dev(archive):
    # Only official train is verified or used. The archive reader validates its checksum.
    name,rows=next(ingest(archive))
    if name!="train.json":
        raise ValueError("official train required")
    approved=[]
    for row in rows:
        try:
            approved.append((name,verify(row)))
        except (ValueError,ArithmeticError):
            pass
    split=structural_groups(approved)[0]
    return [[a for _,a in split[key]] for key in ("train","dev")]


def run(archive):
    start=time.process_time()
    train,dev=verified_train_dev(archive)
    tx,dx=features(train),features(dev)
    idf=np.log((1+len(tx))/(1+(tx>0).sum(0)))+1
    def unit(a):
        a=a*idf
        return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)
    tx,dx=unit(tx),unit(dx)
    trnums=[numbers(t.question) for t in train]
    trroles=[role_windows(t.question) for t in train]
    codes=[compile_program(t.formula,ns)[1] for t,ns in zip(train,trnums,strict=True)]
    by_skeleton=defaultdict(list)
    for i,c in enumerate(codes):
        by_skeleton[skeleton(c)].append(i)
    metrics=defaultdict(Counter)
    transitions=defaultdict(Counter)
    diag=Counter()
    for first in range(0,len(dev),128):
        similarity=dx[first:first+128] @ tx.T
        for d,sim in zip(dev[first:first+128],similarity,strict=True):
            ns,roles=numbers(d.question),role_windows(d.question)
            ranked=list(np.argsort(-sim,kind="stable")[:32])
            candidates=[i for i in ranked if len(trnums[i])==len(ns)]+ranked
            best=next((i for i in candidates if execute(train[i].formula,ns) is not None),None)
            # Candidate eligibility is execution validity only, never correct-vs-incorrect.
            if best is None:
                outcomes=dict.fromkeys(("order","role","reversed_control"),"abstained")
            else:
                base=train[best].formula
                a=assign(trroles[best],roles)
                b=assign(list(reversed(trroles[best])),roles)
                identity=tuple(range(len(trnums[best])))
                diag["same_number_count"]+=int(len(trnums[best])==len(ns))
                diag["role_changed_map"]+=int(a!=identity)
                diag["reversed_changed_map"]+=int(b!=identity)
                used={v for _,args in codes[best] for tag,v in args if tag=="n"}
                diag["role_changed_used_pointer"]+=int(any(a[i]!=i for i in used))
                diag["reversed_changed_used_pointer"]+=int(any(b[i]!=i for i in used))
                pa,pb=remap(codes[best],a),remap(codes[best],b)
                q=execute(base,ns)
                diag["role_changed_result"]+=int(execute(pa,ns)!=q)
                diag["reversed_changed_result"]+=int(execute(pb,ns)!=q)
                outcomes={"order":answer(base,ns,d.gold),"role":answer(pa,ns,d.gold),
                          "reversed_control":answer(pb,ns,d.gold)}
            oracle_key=skeleton(compile_program(d.formula,ns)[1])
            oracle_candidates=by_skeleton.get(oracle_key,())
            same_count=[i for i in oracle_candidates if len(trnums[i])==len(ns)]
            diag["oracle_rows_with_any_neighbor"]+=int(bool(oracle_candidates))
            diag["oracle_rows_with_equal_count_neighbor"]+=int(bool(same_count))
            oracle_order=sorted(same_count or oracle_candidates,key=lambda i:(-sim[i],i))[:32]
            oracle=next((i for i in oracle_order if execute(train[i].formula,ns) is not None),None)
            outcomes["oracle_skeleton_order"]=answer(train[oracle].formula,ns,d.gold) if oracle is not None else "abstained"
            outcomes["oracle_skeleton_role"]=(answer(remap(codes[oracle],assign(trroles[oracle],roles)),ns,d.gold)
                                               if oracle is not None else "abstained")
            for k,v in outcomes.items():
                metrics[k][v]+=1
                if k!="order":
                    transitions[k][outcomes["order"]+"->"+v]+=1
    return {"train":len(train),"dev":len(dev),"metrics":metrics,"paired":transitions,"diagnostic":diag,
            "cpu_s":time.process_time()-start,"peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.archive),sort_keys=True,indent=2)+"\n")

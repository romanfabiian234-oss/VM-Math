"""Screen pinned human TRAIN stories for two nontrivial, distinct branch goals."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from operator import add,sub,mul,truediv
from pathlib import Path
from random import Random
from time import perf_counter

from audit_tree_scope import catalog
from neural_trace_corpus import mentions


SEED=712208
OPERATORS=(add,sub,mul,truediv)


def branch(tree,numbers):
    if tree[0]=="number":
        slots=set(tree[1])
        if not slots: raise ValueError("empty leaf")
        unique={numbers[p] for p in slots}
        if len(unique)!=1: raise ValueError("ambiguous literal aliases")
        return unique.pop(),slots,0
    v,l,n=branch(tree[2],numbers)
    w,r,m=branch(tree[3],numbers)
    return OPERATORS[tree[1]](v,w),l|r,1+n+m


def screen(tree,visible):
    if tree[0]!="operator" or any(x[0]!="operator" for x in tree[2:]):
        return "not_two_calculated_siblings",None
    a,slots,n=branch(tree[2],visible)
    b,used,m=branch(tree[3],visible)
    if slots&used:
        return "ambiguous_or_overlapping_source_operands",None
    if a==b:
        return "indistinguishable_numeric_targets",None
    if a in visible or b in visible:
        return "answer_coincides_with_an_input",None
    if not all(x.denominator==1 and 0<x<=10000 for x in (a,b)):
        return "target_outside_native_scope",None
    return "candidate",dict(answers=[int(a),int(b)],roots=[tree[2][1],tree[3][1]],actions=[n,m],
                            allowed_source_indices=[sorted(slots),sorted(used)])


def write(path,value):
    if path is None: return
    t=path.with_suffix(".tmp")
    t.write_text(json.dumps(value,indent=2,ensure_ascii=True)+"\n")
    t.replace(path)


def run(a):
    wall=perf_counter()
    d,stats=catalog(a.gsm,("train",))
    rows=d["train"]
    candidates=[]
    counters=Counter()
    shapes=Counter()
    sources={}
    for i,q,_,tree in rows:
        nums=[x for _,x in mentions(q,words=True)]
        status,out=screen(tree,nums)
        counters[status]+=1
        if out is not None:
            shapes["/".join(map(str,sorted(out["roots"])))]+=1
            candidates.append((i,out,tree))
            sources[i]=q
    Random(SEED).shuffle(candidates)
    shortlisted=candidates[:240]
    author_questions=[{"source_id":i,"story":sources[i]} for i,_,_ in shortlisted]
    proof_keys=[dict(source_id=i,tree=tree,**meta) for i,meta,tree in shortlisted]
    list_digest=sha256(json.dumps([x[0] for x in shortlisted],separators=(",",":")).encode()).hexdigest()
    write(a.private_author,author_questions)
    write(a.private_proofs,proof_keys)
    return dict(seed=SEED,fit_rows=len(rows),fit_tree_sha256=stats["train"]["checked_tree_targets_sha256"],
                counters=counters,eligible_branch_operations=shapes,shortlisted=len(shortlisted),
                shortlist_ids_sha256=list_digest,wall_seconds=perf_counter()-wall,
                next_gate="at least 60 accepted sibling pairs, >=34/40 initial exact independently reviewed, >=15 per 3 operation/role strata",
                stage="mechanical source facts and labels only; no independently reviewed pairs yet")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--private-author",type=Path)
    p.add_argument("--private-proofs",type=Path)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))

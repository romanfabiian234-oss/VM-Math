"""Create checked near-range number variants of natural training questions only."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from operator import add,sub,mul,truediv
from pathlib import Path
from random import Random
import re

from learned_gsm_baseline import Q,UNK,read,tokens,vocabulary
from learned_trace_planner import LIMIT,MENTIONS,OPS,WORDS
from neural_trace_corpus import LITERAL,Unresolved,annotation,mentions
from train_constant_planner import CORE,prepare

ACTIONS=dict(add=add,sub=sub,mul=mul,div=truediv)
# Units/constraints likely to fix numerical values for non-arithmetic reasons.
RISK=re.compile(r"\b(percent|ratio|half|quarter|dozen|year|age|month|calendar|date|clock|century|"
                r"mile|meter|kilogram|cm|inch|hour|minute|second|week|day|grade|birthday|"
                r"temperature|point|percentages|double|triple|january|february|march|april|june|july|"
                r"august|september|october|november|december)\w*\b|[%:]",re.I)


def fingerprint(s):
    return " ".join(tokens(LITERAL.sub(" numeral ",s)))


def groups(trace,n):
    return "/".join(str(OPS[r.op])+str(int(r.left_slots[0]>=n))+str(int(r.right_slots[0]>=n))
                    for r in trace)


def evaluate(raw,trace):
    values=list(raw)
    for move in trace:
        u,v=move.left_slots,move.right_slots
        if len(u)!=1 or len(v)!=1:
            raise Unresolved("ambiguous provenance")
        x,y=values[u[0]],values[v[0]]
        try:
            z=ACTIONS[move.op](x,y)
        except ZeroDivisionError:
            raise Unresolved("undefined variant step") from None
        if z.denominator!=1 or not 0<=z<=50000:
            raise Unresolved("nonintegral or out-of-range variant")
        values.append(z)
    return values[len(raw):]


def eligible(row):
    q=row["question"]
    if RISK.search(q):
        raise Unresolved("fixed-context risk")
    given=mentions(q,words=True)
    numbers=mentions(q,words=False)
    if given!=numbers or not 2<=len(numbers)<=8:
        raise Unresolved("implicit or unsupported number inventory")
    if len(tokens(q))>=WORDS:
        raise Unresolved("input length")
    if any(not q[a:b].isdigit() or not 2<=v<=500 for (a,b),v in numbers):
        raise Unresolved("not a mutable plain count")
    values=[v for _,v in numbers]
    if len(set(values))!=len(values):
        raise Unresolved("equal source quantities")
    _,trace=annotation(q,row["answer"])
    if not 1<=len(trace)<=3 or len(trace)>=LIMIT:
        raise Unresolved("trace length")
    original=evaluate(values,trace)
    if original!=[m.result for m in trace]:
        raise Unresolved("source replay mismatch")
    return numbers,trace,original


def variant(row,given,trace,old,seed):
    q=row["question"]
    values=[v for _,v in given]
    n=len(values)
    used=sorted({p for m in trace for p in (*m.left_slots,*m.right_slots) if p<n})
    options=[(i,delta) for i in used for delta in (-3,-2,-1,1,2,3)]
    Random(int.from_bytes(sha256(f"{seed}:{q}".encode()).digest()[:8],"big")).shuffle(options)
    for i,delta in options:
        a,b=given[i][0]
        if re.match(r"(?:-dollar| dollar)?\s+bills?\b",q[b:],re.I):
            continue
        value=values[i]+delta
        if not 2<=value<=500 or len(str(value))!=len(str(values[i])):
            continue
        if any((v<value)!=(v<values[i]) or v==value for j,v in enumerate(values) if j!=i):
            continue
        shifted=values.copy()
        shifted[i]=value
        try:
            answers=evaluate(shifted,trace)
        except Unresolved:
            continue
        if answers[-1]==old[-1] or any(a==0 and b!=0 or a!=0 and b==0 for a,b in zip(answers,old,strict=True)):
            continue
        # Prevent two candidates which were different in the source account
        # from collapsing to an equal value and making the old IDs ambiguous.
        original=values+old
        updated=shifted+answers
        if any(original[j]!=original[k] and updated[j]==updated[k]
               for j in range(len(updated)) for k in range(j)):
            continue
        modified=q[:a]+str(value)+q[b:]
        if [x for _,x in mentions(modified,words=True)]!=shifted or fingerprint(modified)!=fingerprint(q):
            continue
        return modified,answers[-1]
    raise Unresolved("no matched perturbation found")


def convert(q,given,trace,d):
    n=len(given)
    def lift(raw):
        return tuple(i if i<n else CORE+i-n for i in raw)
    return ([Q,*[d.get(w,UNK) for w in tokens(q)]],
            [1+len(tokens(q[:a])) for (a,_),_ in given],
            [(OPS[x.op],lift(x.left_slots),lift(x.right_slots)) for x in trace])


def corpus(data,seed=54813,*,keep_records=False):
    train=read(data,"train")
    # Only question bodies are used here, as a deny-list, never test labels.
    outside={fingerprint(r["question"]) for r in read(data,"test")}
    v,d=vocabulary(train)
    fitted_v,_,_,ids=prepare(data,include_source_ids=True)
    if fitted_v!=v:
        raise Unresolved("vocabulary changed")
    # Ensure the diagnostic source was not already visible to the warm
    # planner: check both literal/enhanced split decisions by source id.
    fit_ids=set(ids["enhanced"]["train"])
    fit_families={fingerprint(train[i]["question"]) for i in fit_ids}
    compiled=[]
    denied=Counter()
    for i,row in enumerate(train):
        q=row["question"]
        family=fingerprint(q)
        if family in outside:
            denied["matches external family"]+=1
            continue
        try:
            given,trace,old=eligible(row)
            old_mark=groups(trace,len(given))
            structure_held=sha256(old_mark.encode()).digest()[0]%5==0
            new,answer=variant(row,given,trace,old,seed)
            if structure_held and family in fit_families:
                raise Unresolved("diagnostic family present in earlier fit")
            if not structure_held and i not in fit_ids:
                raise Unresolved("variant source not eligible for fitting")
            compiled.append((family,structure_held,row,old,answer,trace,given,new))
        except Unresolved as e:
            denied[str(e)]+=1
    families={f for f,held,*_ in compiled if held}
    # Match the original structural exclusion, plus exclude all sibling
    # fingerprints from fitting even if their annotation differs.
    panels={"train":[],"structure":[]}
    records={"train":[],"structure":[]}
    counts=Counter()
    for family,_,row,old,answer,trace,given,new in compiled:
        panel="structure" if family in families else "train"
        q=row["question"]
        if keep_records:
            records[panel].extend((dict(question=q,answer=f"#### {old[-1]}"),
                                   dict(question=new,answer=f"#### {answer}")))
        a,b=convert(q,given,trace,d),convert(new,given,trace,d)
        assert a[1:]==b[1:] and len(a[0])==len(b[0])
        panels[panel].append((a,b))
        counts[f"{panel}_{len(trace)}_actions"]+=1
    summary=dict(seed=seed,source_rows=len(train),groups=dict(counts),declined=denied,
                 fit_pairs=len(panels["train"]),held_pairs=len(panels["structure"]),
                 transformation="one used literal ±1 to 3; invariant digit width, ordering, valid integer provenance")
    return v,panels,summary,records


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    a=p.parse_args()
    print(json.dumps(corpus(a.data)[2],indent=2))

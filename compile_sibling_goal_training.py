"""Pin paired intrinsic goals to visible original TRAIN spans before creating fit inputs."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from operator import add,sub,mul,truediv
from pathlib import Path

from learned_gsm_baseline import Q,UNK,read,tokens
from learned_trace_planner import LIMIT,MENTIONS,WORDS
from neural_trace_corpus import mentions
from train_constant_planner import CORE,prepare


ACCEPTED="4606f713642559e330756095bf3901a20b8d87f6fa47ee06f025204c9e0e4390"
FAMILIES={"0/0","0/2","2/2"}
OPS=(add,sub,mul,truediv)


def leaf_refs(t,visible,steps,path="",bindings=None,seen=None):
    if t[0]=="number":
        slots=tuple(t[1])
        if len(slots)!=1:
            if bindings is None or path not in bindings or bindings[path] not in slots:
                raise ValueError("ambiguous_literal_span")
            slots=(bindings[path],)
            seen.add(path)
        val=visible[slots[0]]
        return slots,val
    k,left,right=t[1:]
    p,x=leaf_refs(left,visible,steps,path+"L",bindings,seen)
    q,y=leaf_refs(right,visible,steps,path+"R",bindings,seen)
    if k==3 and not 1<=y<=100:
        raise ValueError("division_scope")
    z=OPS[k](x,y)
    if not (z.denominator==1 and 0<=z<10**8):
        raise ValueError("intermediate_scope")
    idx=(CORE+len(steps),)
    steps.append((k,p,q))
    return idx,z


def first_options(step):
    op,l,r=step
    out={(op,a,b) for a in l for b in r}
    return out|{(op,b,a) for _,a,b in out} if op in (0,2) else out


def compile_pair(original,row,proof,dictionary,attributions=None):
    body=row["body"].strip()
    visible=tuple(n for _,n in mentions(body,words=True))
    earlier=tuple(n for _,n in mentions(original,words=True))
    if visible!=earlier: raise ValueError("body_quantity_slots_reordered")
    if len(visible)>MENTIONS: raise ValueError("source_budget")
    if len(row["queries"])!=2 or len(row["answers"])!=2 or proof["answers"]!=row["answers"]:
        raise ValueError("accepted provenance mismatch")
    forms=[]
    score=[]
    bound={}
    if attributions:
        first=mentions(original,words=True)
        second=mentions(body,words=True)
        for path,record in attributions.items():
            i=record["slot"]
            if not 0<=i<len(first) or i>=len(second):
                raise ValueError("binding_span_out_of_range")
            (s,e),p=first[i]
            (x,y),q=second[i]
            if p!=q or (s,e)!=tuple(record["original_offsets"]) or (x,y)!=tuple(record["body_offsets"]) or (
                original[s:e]!=record["original_literal"] or body[x:y]!=record["body_literal"]):
                raise ValueError("binding_source_or_rewrite_differs")
            bound[path]=i
    used=set()
    for branch,tree,q,answer in zip(("L","R"),proof["tree"][2:],row["queries"],row["answers"],strict=True):
        steps=[]
        _,value=leaf_refs(tree,visible,steps,branch,bound,used)
        if value!=Fraction(answer) or not 1<=len(steps)<LIMIT:
            raise ValueError("branch_target_or_length_differs")
        text=body+" "+q
        encoded=[Q,*[dictionary.get(w,UNK) for w in tokens(text)]]
        p=mentions(text,words=True)
        if len(p)>MENTIONS or len(encoded)>WORDS:
            raise ValueError("rewritten_text_budget")
        if tuple(n for _,n in p[:len(visible)])!=visible:
            raise ValueError("rewritten_source_order_changed")
        positions=[1+len(tokens(text[:start])) for (start,_),_ in p]
        if max(positions)>=len(encoded) or len(set(positions[:len(visible)]))!=len(visible):
            raise ValueError("bad or colliding source pointer")
        score.append(first_options(steps[0]))
        forms.append((encoded,positions,steps))
    if set(bound)!=used: raise ValueError("stale leaf binding")
    if score[0]&score[1]:
        raise ValueError("not_distinct_at_first_action")
    family="/".join(map(str,sorted(proof["roots"])))
    return dict(source_id=row["source_id"],family=family,forms=forms)


def strata_met(counts):
    return sum(counts.values())>=60 and all(counts[k]>=15 for k in FAMILIES)


def run(a):
    raw=a.accepted.read_bytes()
    if sha256(raw).hexdigest()!=ACCEPTED: raise ValueError("accepted review digest differs")
    gold=json.loads(a.proofs.read_text())
    source={r["source_id"]:r for r in gold}
    if len(source)!=len(gold): raise ValueError("duplicate proofs")
    old=read(a.gsm,"train")
    vocab,_,_,idx=prepare(a.gsm,include_source_ids=True)
    fit=set(idx["enhanced"]["train"])
    held=set(idx["enhanced"]["held"])
    if fit&held: raise ValueError("structural leakage")
    dic={w:i for i,w in enumerate(vocab)}
    kept=[];counts=Counter();rejected=Counter();details={}
    annotation={}; annotation_sha=None
    if a.bindings is not None:
        raw_bindings=a.bindings.read_bytes()
        annotation_sha=sha256(raw_bindings).hexdigest()
        if not a.bindings_sha256 or annotation_sha!=a.bindings_sha256:
            raise ValueError("changed reviewed alias bindings")
        mapping=json.loads(raw_bindings)
        if mapping["reviewed_source_sha256"]!=ACCEPTED or mapping["proof_manifest_sha256"]!=sha256(a.proofs.read_bytes()).hexdigest():
            raise ValueError("bindings not linked to exact source and proof")
        if len(set(mapping["independent_reviewers"]))!=2:
            raise ValueError("independent reviewed role bindings required")
        annotation={int(k):z for k,z in mapping["bindings"].items()}
    rows=json.loads(raw)
    for r in rows:
        i=r["source_id"]
        if i not in fit or i in held or i not in source: raise ValueError("nonfit identity")
        try:
            entry=compile_pair(old[i]["question"],r,source[i],dic,annotation.get(i))
        except (ValueError,ArithmeticError) as e:
            rejected[str(e)]+=1;details[i]=str(e)
            continue
        counts[entry["family"]]+=1;kept.append(entry)
    blob=json.dumps(kept,sort_keys=True,separators=(",",":")).encode()
    if a.private_output:
        tmp=a.private_output.with_suffix(".tmp");tmp.write_bytes(blob);tmp.replace(a.private_output)
    return dict(reviewed_pairs=len(rows),compiled_pairs=len(kept),strata=counts,rejected=rejected,
                excluded_source_ids=details,fit_ready=strata_met(counts),compiled_sha256=sha256(blob).hexdigest(),
                source_gate_sha256=ACCEPTED,binding_review_sha256=annotation_sha,scope="training-only numbered pointer labels, reject unreviewed role aliases")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","proofs","accepted"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--private-output",type=Path)
    p.add_argument("--bindings",type=Path)
    p.add_argument("--bindings-sha256")
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))

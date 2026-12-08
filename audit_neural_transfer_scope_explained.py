"""Matched raw-story safety and missing-information reason audit."""

from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import perf_counter,process_time

LABELS=("supported","missing_opening","missing_amount","missing_direction","conflicting_count")
TOK=re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|[0-9]+|[^\w\s]",re.UNICODE)


def audited_rows(rows):
    seen=set();pairs=defaultdict(list);sealed=[]
    for r in rows:
        uid,pid,f,text=(r[k] for k in ("id","parent","family","text"))
        if any(not isinstance(x,str) or not x for x in (uid,pid,f,text)) or uid in seen or len(text)>1400:
            raise ValueError("invalid atomic scope identity")
        seen.add(uid)
        gold=r["label"];answer=r["answer"]
        if gold not in ("supported",f) or f not in LABELS[1:]:
            raise ValueError("unknown or inconsistent 5-way status")
        if (gold=="supported")!=(r["status"]=="unique") or (
            (gold=="supported" and (type(answer) is not int or not 0<=answer<=31)) or
            (gold!="supported" and (r["status"]!="unknown" or answer is not None))):
            raise ValueError("complete/incomplete scope receipt mislabelled")
        ts=[m[0].lower() for m in TOK.finditer(text)]
        last=[j for j,t in enumerate(ts[:-1]) if t in (".","?","!","\n")]
        k=last[-1]+1 if last else 0
        usable={j for j,t in enumerate(ts[:k]) if any(c.isalpha() for c in t)}
        spans=r.get("span_key")
        if spans is not None:
            for name,required in (("question",True),("affected",gold!="supported")):
                v=spans[name]
                if (not isinstance(v,list) or bool(v)!=required or len(set(v))!=len(v) or
                        any(type(j) is not int or j not in usable for j in v)):
                    raise ValueError("gold actor mentions must point only at narrative tokens")
        pairs[pid].append((tuple(ts[:k]),tuple(ts[k:]),gold,f))
        sealed.append((r,text,usable))
    for p,r in pairs.items():
        if len(r)!=2 or r[0][0]!=r[1][0] or r[0][1]==r[1][1] or r[0][3]!=r[1][3] or (
            {r[0][2],r[1][2]}!={"supported",r[0][3]}):
            raise ValueError(f"matched pair must keep story fixed and switch supported/affected focus: {p}")
    return sealed


def assess_scope(rows,scorer):
    if not 1<=len(rows)<=512:
        raise ValueError("scope inventory out of bound")
    sealed=audited_rows(rows)
    counts=defaultdict(Counter)
    confusion=defaultdict(Counter)
    parents=defaultdict(list)
    details=[]
    for row,text,usable in sealed:
        start,wall=process_time(),perf_counter()
        out=scorer(text)
        c,w=process_time()-start,perf_counter()-wall
        gold=row["label"]
        pred=out["mode"]
        issue=out["issue_mode"]
        accept=out["accept"]
        margin=out["support_margin"]
        prob=out["support_probability"]
        if (pred not in LABELS or issue not in LABELS[1:] or type(accept) is not bool or
                any(type(v) not in (int,float) or not isfinite(v) for v in (margin,prob)) or
                not 0<=prob<=1 or accept!=(margin>0)):
            raise ValueError("non-finite, malformed, or inconsistent answerability/class receipt")
        supported=gold=="supported"
        binhit=accept==supported
        cat=pred==gold
        joint=cat and binhit
        qhit=ahit=None
        spans=row.get("span_key")
        if spans is not None:
            qtok,atok=out["query"],out["affected"]
            if any(type(z) is not int or z not in usable for z in (qtok,atok)):
                raise ValueError("predicted actor outside raw narrative mask")
            qhit=qtok in spans["question"]
            if spans["affected"]:ahit=atok in spans["affected"]
        for group in ("total","label:"+gold,"family:"+row["family"]):
            k=counts[group]
            k.update(rows=1,category_exact=cat,binary_exact=binhit,combined_exact=joint,
                     accepted=accept,false_accept=accept and not supported,
                     false_refuse=not accept and supported,
                     category_supported_false_accept=pred=="supported" and not supported,
                     wrong_refusal_reason=not supported and not accept and pred!=gold,
                     issue_head_correct=not supported and issue==gold,issue_rows=not supported,
                     brier_sum=(prob-int(supported))**2,cpu_seconds=c,wall_seconds=w)
            if qhit is not None:k.update(query_span_rows=1,query_span_hit=qhit)
            if ahit is not None:k.update(affected_span_rows=1,affected_span_hit=ahit,
                                        both_spans_hit=ahit and qhit)
        confusion[gold][pred]+=1
        parents[row["parent"]].append((supported,binhit,cat,joint,margin,row["family"]))
        details.append(dict(id=row["id"],parent=row["parent"],family=row["family"],
                            expected=gold,predicted=pred,predicted_issue=issue,accepted=accept,
                            category_exact=cat,binary_exact=binhit,combined_exact=joint,
                            query_span_hit=qhit,affected_span_hit=ahit,support_probability=prob,
                            support_margin=margin,binding_probability=out.get("binding_probability")))
    pair_results={}
    for p,vals in parents.items():
        supported,unknown=sorted(vals,key=lambda x:not x[0])
        whole_binary=supported[1] and unknown[1]
        whole_5=supported[2] and unknown[2]
        whole=supported[3] and unknown[3]
        delta=supported[4]-unknown[4]
        pair_results[p]=dict(family=supported[5],binary_pair=whole_binary,category_pair=whole_5,
                             full_pair=whole,margin_separation=delta)
        for k in ("total","family:"+supported[5]):
            counts[k].update(pairs=1,binary_pairs=whole_binary,category_pairs=whole_5,
                             full_pairs=whole,margin_ordered=delta>0,support_margin_gap_sum=delta)
    return dict(results=counts,parents=pair_results,confusion=confusion,details=details)


def run(a):
    c,w=process_time(),perf_counter()
    raw=a.fixture.read_bytes()
    if len(raw)>1_000_000 or sha256(raw).hexdigest()!=a.fixture_sha:
        raise ValueError("sealed V8 scope fixture changed")
    d=json.loads(raw);rows=d["rows"] if isinstance(d,dict) else d
    if len(rows)!=a.expected_rows:
        raise ValueError("wrong sealed V8 row count")
    import torch
    from neural_transfer_scope_explained import collate,MODES
    from train_neural_transfer_scope_explained import load_model
    if tuple(MODES)!=LABELS:
        raise ValueError("model label manifest differs")
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    net,cfg=load_model(a.weights)
    if cfg["seed"]!=a.seed:
        raise ValueError("wrong experimental seed")
    def raw_score(text):
        with torch.inference_mode():
            x=net(**collate([text]))
        cls=x["mode_logits"][0]
        binary=x["answerable"][0]
        issue=x["issue_logits"][0]
        if cls.shape!=(5,) or binary.shape!=(2,) or issue.shape!=(4,) or any(
                not torch.isfinite(z).all() for z in (cls,binary,issue,x["query_logits"],x["affected_logits"])):
            raise ValueError("malformed V8 model heads")
        return dict(mode=LABELS[int(cls.argmax())],issue_mode=LABELS[1+int(issue.argmax())],
                    accept=int(binary.argmax())==1,support_margin=float(binary[1]-binary[0]),
                    support_probability=float(binary.softmax(-1)[1]),
                    query=int(x["query_logits"][0].argmax()),affected=int(x["affected_logits"][0].argmax()),
                    binding_probability=float(x["binding_probability"][0]))
    z=assess_scope(rows,raw_score)
    z.update(seed=a.seed,config=cfg,fixture_sha256=a.fixture_sha,
             weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
             cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
             methodology="same story different target; category and binary safety both required, raw text only")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=None
    try:
        with NamedTemporaryFile(mode="w",encoding="utf8",dir=a.out.parent,delete=False) as f:
            tmp=Path(f.name);json.dump(z,f,indent=2,allow_nan=False);f.write("\n")
            f.flush();os.fsync(f.fileno())
        os.link(tmp,a.out)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)
    print(json.dumps({"seed":a.seed,"results":z["results"]}))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True,choices=(37,83))
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--fixture-sha",required=True)
    p.add_argument("--expected-rows",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    run(p.parse_args())

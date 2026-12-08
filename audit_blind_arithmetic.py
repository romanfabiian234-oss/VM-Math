"""Seal and evaluate original arithmetic stories independent of model development."""
import argparse
import ast
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from operator import add,sub,mul,truediv
from pathlib import Path
import re
import resource
from time import perf_counter,process_time

import numpy as np
import torch

from audit_aggregate_width import Deny, key, read_gsm, read_svamp, read_asdiv, ASDIV_PIN, PIN as AGGREGATE_PIN
from audit_constant_planner_external import evaluate
from audit_neural_plan_execution import arithmetic
from learned_division_selector import Ranker
from neural_paired_metrics import paired_changes
from neural_trace_corpus import mentions

FAMS={"time_rate","proportion","grouping","cash","geometry","inventory"}
PAIR_PINS=("5ae4df0c8eba9eeaa27e0c0bc658d6802ecabf850b4580b4cb8f311a637cac69",
           "493d7bf19b53bcab0c731ce7b9ba16bfb69becdc65c4971dc7491991ec1aad47",
           "ca2a205162dcd7dc301bb0e6a8185f2a77c7dc34cc7720f64d5c314ef5b0561a")
OPS={ast.Add:(0,add),ast.Sub:(1,sub),ast.Mult:(2,mul),ast.Div:(3,truediv)}
CANDIDATES={"fixed-grad","capped-grad","replay","ordinary","original"}


def expression(text):
    if not re.fullmatch(r"[0-9()+*/. -]{3,100}",text):
        raise ValueError("not exact arithmetic")
    literals,operations=[],[]
    def descend(node,depth=0):
        if depth>8:
            raise ValueError("reference is too deep")
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            s=ast.get_source_segment(text,node)
            if not re.fullmatch(r"\d+(?:\.\d+)?",s):
                raise ValueError("unsupported literal")
            x=Fraction(s)
            literals.append(x)
            return x
        if isinstance(node,ast.BinOp) and type(node.op) in OPS:
            a,b=descend(node.left,depth+1),descend(node.right,depth+1)
            tag,f=OPS[type(node.op)]
            operations.append(tag)
            return f(a,b)
        raise ValueError("unsupported expression")
    value=descend(ast.parse(text,mode="eval").body)
    return value,literals,operations


def previous(gsm,svamp,asdiv,aggregate,pair_files):
    for part in ("train","test"):
        yield from (x["question"] for x in read_gsm(gsm,part))
    yield from (r["Body"]+" "+r["Question"] for r in read_svamp(svamp))
    yield from (b+" "+q for b,q,_,_ in read_asdiv(asdiv,ASDIV_PIN))
    b=aggregate.read_bytes()
    if sha256(b).hexdigest()!=AGGREGATE_PIN:
        raise ValueError("wrong Aggregate coverage input")
    yield from (x["sQuestion"] for x in json.loads(b))
    for p,pin in zip(pair_files,PAIR_PINS,strict=True):
        raw=p.read_bytes()
        if sha256(raw).hexdigest()!=pin:
            raise ValueError("wrong previous paired source")
        for line in raw.splitlines():
            yield from (x["question"] for x in json.loads(line)["queries"])


def seal(a):
    start=perf_counter()
    prior=Deny(previous(a.gsm,a.svamp,a.asdiv,a.aggregate,a.prior_pairs))
    local=Deny(())
    total=Counter()
    ignored={}
    accepted=[]
    seen=set()
    quarantine=json.loads(a.quarantine.read_text()) if a.quarantine else {}
    if type(quarantine) is not dict or any(type(v) is not str for v in quarantine.values()):
        raise ValueError("invalid independent review exceptions")
    sources={}
    for file in a.shards:
        blob=file.read_bytes()
        sources[file.name]=sha256(blob).hexdigest()
        for r in json.loads(blob):
            if set(r)!={"id","family","question","expr","answer"} or not re.fullmatch(r"(?:blind-[ac]|b)-\d\d",r["id"]):
                raise ValueError("unexpected panel structure")
            rid=r["id"]
            if rid in seen:
                raise ValueError("duplicate id")
            seen.add(rid)
            total["authored"]+=1
            if rid in quarantine:
                ignored[rid]="independent_audit_exception"
                continue
            try:
                value,inputs,ref=expression(r["expr"])
                q=r["question"]
                family=r["family"]
                if family not in FAMS or not 20<=len(q.split())<=86 or not q.endswith("?"):
                    raise ValueError("unexpected question shape")
                if not 2<=len(ref)<=5 or not 0<value<=50000 or value!=Fraction(r["answer"]):
                    raise ValueError("wrong answer or step count")
                visible={n for _,n in mentions(q,words=True)}
                missing=set(inputs)-visible
                if missing:
                    raise ValueError("expression literal absent from input")
                k=key(q)
                reason=prior.reason(k) or local.reason(k)
                if reason:
                    raise ValueError(reason)
                local.add(k)
                accepted.append(dict(id=rid,family=family,question=q,answer=f"#### {value}",reference_operator_ids=ref))
                total["accepted"]+=1
                total["family:"+family]+=1
            except (SyntaxError,ValueError,ZeroDivisionError) as e:
                ignored[rid]=str(e)
    if set(quarantine)-seen:
        raise ValueError("quarantine points to missing questions")
    dirs={k[7:]:v for k,v in total.items() if k.startswith("family:")}
    accepted.sort(key=lambda row:row["id"])
    data=(json.dumps(accepted,sort_keys=True,ensure_ascii=True,separators=(",",":"))+"\n").encode()
    # A compact pilot still requires both original shards and enough cases.
    if not (len(accepted)>=52 and len(dirs)>=6 and min(dirs.values())>=5):
        raise ValueError(f"insufficient blind coverage: {dict(total)}, exclusions={ignored}")
    if a.sealed.exists():
        if a.sealed.read_bytes()!=data:
            raise FileExistsError("refusing to alter an existing blind panel")
    else:
        temp=a.sealed.with_suffix(".tmp")
        temp.write_bytes(data)
        temp.replace(a.sealed)
    return dict(panel_sha256=sha256(data).hexdigest(),shards=sources,coverage=dict(total),previous_paired_file_sha256=PAIR_PINS,
                excluded=ignored,review_exceptions=quarantine,duplicate_jaccard=.8,wall_seconds=perf_counter()-start)


def run(a):
    start,cs=perf_counter(),process_time()
    raw=a.panel.read_bytes()
    if sha256(raw).hexdigest()!=a.expected_sha256:
        raise ValueError("wrong pre-evaluation seal")
    rows=json.loads(raw)
    torch.set_num_threads(a.threads)
    division=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        info=json.loads(str(z["metadata"]))
        if info["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong arithmetic pair")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    core=arithmetic(a.arithmetic)
    cache={}
    reference={}
    seen=set()
    by_family=Counter(row["family"] for row in rows)
    scores=[]
    for w in a.weights:
        d=evaluate(w,rows,core,division,offline=False,with_indices=True,trace_audit=True,
                   batch_size=48,arith_cache=cache)
        c=d["config"]
        mode=c.get("paired_replay","original")
        seed=c["seed"]
        if mode not in CANDIDATES or (seed,mode) in seen:
            raise ValueError("unexpected variant")
        seen.add((seed,mode))
        got=set(d["verified_indices"]["neural"])
        if mode=="original":
            reference[seed]=got
        if seed not in reference:
            raise ValueError("place original model before its comparisons")
        facts=Counter(rows[i]["family"] for i in got)
        scores.append(dict(seed=seed,mode=mode,weights_sha256=d["weights_sha256"],
                           counts=d["counters"]["neural"],paired_against_original=paired_changes(reference[seed],got),
                           correct_by_family=dict(facts),correct_ids=[rows[i]["id"] for i in sorted(got)],
                           trace_shape=d["neural_trace_shape"]))
    return dict(panel_sha256=a.expected_sha256,questions=len(rows),by_family=dict(by_family),scores=scores,
                wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cs,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    s=sub.add_parser("seal")
    for arg in ("gsm","svamp","asdiv","aggregate","sealed"):
        s.add_argument("--"+arg,type=Path,required=True)
    s.add_argument("--quarantine",type=Path)
    s.add_argument("--prior-pairs",nargs=3,type=Path,required=True)
    s.add_argument("shards",nargs="+",type=Path)
    s.add_argument("--threads",choices=(1,2),type=int,default=1)
    v=sub.add_parser("evaluate")
    v.add_argument("panel",type=Path)
    v.add_argument("expected_sha256")
    v.add_argument("weights",nargs="+",type=Path)
    v.add_argument("--threads",type=int,choices=(1,2),default=2)
    v.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    v.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    a=p.parse_args()
    print(json.dumps(seal(a) if a.mode=="seal" else run(a),indent=2,sort_keys=True))

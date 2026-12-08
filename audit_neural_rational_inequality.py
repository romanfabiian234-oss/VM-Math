"""Compare complete learned sign partitions to independent exact original samples."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from experimental_neural_rational_inequality import solve_inequality,_endpoint
from train_value_support_verifier import atom
from vm_inverse_policy import load_policy
from vm_math_affine_neural_expression import parser_for
from vm_neural_inequality_oracle import _compare,_cut,classify_inequality,equal_cut,verify_inequality
from vm_root_digit_policy import compile_policy,load_policy as load_digits


def point_value(x,cuts,ints,pts,excluded):
    u=(Fraction(x),Fraction(0),Fraction(0))
    for j,t in enumerate(cuts):
        c=_compare(u,_cut(t))
        if c==0:return not excluded[j],bool(pts[j])
        if c<0:return True,bool(ints[j])
    return True,bool(ints[-1])


def endpoint_eq(a,b):
    return (a is None and b is None) or (a is not None and b is not None and equal_cut(a,b))


def render_components(z):
    return [dict(lower=_endpoint(c["lower"]),upper=_endpoint(c["upper"]),
                 lower_closed=c["lower_closed"],upper_closed=c["upper_closed"])
            for c in z["components"]]


def component_truth(z,cs):
    a=_cut(z)
    for c in cs:
        lo,hi=c["lower"],c["upper"]
        lc,hc=c["lower_closed"],c["upper_closed"]
        if lo is not None:
            d=_compare(a,_cut(lo))
            if d<0 or d==0 and not lc:continue
        if hi is not None:
            d=_compare(a,_cut(hi))
            if d>0 or d==0 and not hc:continue
        return True
    return False


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    _,b,ar,*_=load_stack(a.stack,a.seed);m,cfg=load_policy(a.inverse);q,d=load_digits(a.digits)
    if (cfg["arm"],cfg["seed"],d["seed"])!=("local",a.seed,a.seed):raise ValueError("wrong weights")
    q=compile_policy(q);p=parser_for(7 if a.seed==37 else 23)
    src=a.fixture.read_bytes()
    if sha256(src).hexdigest()!=a.expect_sha:
        raise ValueError("independent panel changed")
    rows=json.loads(src);metrics=Counter();details=[];families=defaultdict(list);t=process_time()
    for row in rows:
        e=row["inequality"];gold=classify_inequality(e)
        if gold["status"]!=row["status"]:raise ValueError("oracle and author disagree: "+row["id"])
        tm=perf_counter();x=solve_inequality(e,p,m,b,ar,width=a.width,root_choose=lambda r:q[r],primitive_cross=a.primitive_cross);seconds=perf_counter()-tm
        cuts=[_endpoint(y["point"]) for y in x["points"]]
        open_truth=[bool(z["selected"]) for z in x["intervals"]]
        cut_truth=[bool(z["selected"]) for z in x["points"]]
        excluded=[bool(z["excluded"]) for z in x["points"]]
        topo=False;diag=None;prov=0;merged=render_components(x)
        if x["status"]=="ok":
            if len(open_truth)!=len(cuts)+1:raise ValueError("invalid partition shape")
            for i,z in enumerate(x["intervals"]):
                l=cuts[i-1] if i else None; h=cuts[i] if i<len(cuts) else None
                if not endpoint_eq(_endpoint(z["lower"]),l) or not endpoint_eq(_endpoint(z["upper"]),h):
                    raise ValueError("inconsistent reported interval bounds")
            cert=verify_inequality(e,dict(status="solved",cuts=cuts,open_truth=open_truth,cut_truth=cut_truth))
            topo=bool(cert["ok"] and excluded==["hole" in k.split("+") for k in gold.get("cut_kinds",[])])
            diag=cert.get("reason")
            if topo:
                comp_ok=(all(k is None or any(equal_cut(k,t) for t in cuts)
                               for c in merged for k in (c["lower"],c["upper"])) and
                    all(component_truth(t,merged)==truth for t,truth in zip(cuts,gold["cut_truth"],strict=True)) and
                    all(component_truth(t,merged)==truth for t,truth in zip(gold["samples"],gold["open_truth"],strict=True)))
                if not comp_ok:topo=False;diag="canonical_components_changed_truth"
            for z in row["points"]:
                prov+=int(point_value(z["x"],cuts,open_truth,cut_truth,excluded)==(z["valid"],z["inside"]))
        elif x["status"]=="refused":
            if cuts or open_truth or cut_truth or merged:raise ValueError("numerical leakage on refusal")
            topo=gold["status"]=="refused"
        exact=bool(topo and (gold["status"]=="refused" or prov==len(row["points"])))
        r=dict(id=row["id"],family=row["family"],gold=gold["status"],status=x["status"],reason=x["reason"],
               exact=exact,point_checks=prov,point_total=len(row["points"]),cuts=cuts,open_truth=open_truth,
               cut_truth=cut_truth,excluded=excluded,components=merged,proof=x["proof"],diagnostic=diag,seconds=seconds)
        if row.get("parent"):families[row["parent"]].append(r)
        details.append(r);metrics.update(n=1,exact=int(exact),solved_exact=int(exact and x["status"]=="ok"),
          false_partition=int(not exact and x["status"]=="ok"),point_checks=prov,point_total=len(row["points"]),
          refused=int(x["status"]=="refused"),wall=seconds)
        print(json.dumps([row["id"],exact,x["status"],x["reason"],diag]),flush=True)
    for batch in families.values():
        if len(batch)!=2:raise ValueError("unpaired equivalent source")
        a1,b1=batch
        same=(len(a1["cuts"])==len(b1["cuts"]) and all(equal_cut(x,y) for x,y in zip(a1["cuts"],b1["cuts"],strict=True))
            and all(a1[k]==b1[k] for k in ("open_truth","cut_truth","excluded")))
        metrics.update(source_pairs=1,consistent_pairs=int(same and all(x["exact"] for x in batch)))
    a0=dict(seed=a.seed,width=a.width,fixture_sha=a.expect_sha,results=metrics,details=details,cpu_seconds=process_time()-t)
    atom(a.out,a0);print(json.dumps(metrics))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--threads",type=int,default=1)
    p.add_argument("--seed",type=int,choices=(37,83),default=37);p.add_argument("--width",type=int,choices=(24,30),default=24)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--primitive-cross",action="store_true")
    p.add_argument("--expect-sha",default="e3f2d5a0e9ac513c07ccfe55f6d5bc5694fa7921f40687b42531be176f3d050b")
    for k in ("fixture","inverse","digits","out"):p.add_argument("--"+k,type=Path,required=True)
    audit(p.parse_args())

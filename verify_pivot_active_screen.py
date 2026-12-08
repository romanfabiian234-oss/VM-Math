"""Collect learned-ALU labels from selected training-only screening proposals."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_learned_scaled_gauss import packed
from learned_scaled_gauss import gauss
from pivot_risk_certificate import verify
from pivot_risk_experiment import admitted,completed_widths,unit_first
from pivot_risk_model import candidate_features,select_height
from train_value_support_verifier import atom


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);c=process_time()
    p=a.screen.read_bytes();proposals=json.loads(p)["admitted_for_training_only"]
    if len(proposals)<6:raise ValueError("screen did not yield enough original training sources")
    groups={};picked=[]
    for x in proposals:
        k=(x["family"],len(x["matrix"]))
        groups.setdefault(k,[]).append(x)
    for j in range(max(map(len,groups.values()))):
        for t in sorted(groups):
            if len(groups[t])>j:picked.append(groups[t][j])
    selected=picked[a.lo:a.hi]
    if not selected or not 0<=a.lo<a.hi:raise ValueError("empty active label verification shard")
    _,b,ar,*_=load_stack(a.stack,a.seed);report=Counter();rows=[]
    for x in selected:
        q=tuple(tuple(Q(v) for v in u) for u in x["matrix"])
        if not admitted(q,24):raise ValueError("screened input not representable")
        preview={int(k):v for k,v in x["bounded_train_preview"].items()}
        arr=packed(q);features={}
        def baseline(e,u,c,s,n,d):
            r=unit_first(e,u)
            if not c:
                y,z=candidate_features(e,u,c,s,n,d)
                h=select_height(e,u,c,s,n,d)
                if x["unit_first"]!=r or x["height"]!=h:raise ValueError("training preview controls differ")
                features.update({int(k):v.tolist() for k,v in zip(y,z)})
            return r
        z=gauss(*arr,b,ar,unit_first,state_select=baseline)
        if set(features)!=set(preview):raise ValueError("active eligible set differs")
        unit=x["unit_first"];height=x["height"]
        desirable=[j for j,w in preview.items() if w]
        difficult=[j for j,w in preview.items() if not w]
        observe=list(dict.fromkeys([unit,height,desirable[0],difficult[0],*desirable,*difficult]))[:4]
        actual=[];excluded=[]
        for j in observe:
            r=z if j==unit else gauss(*arr,b,ar,unit_first,pivot_prefix=(j,))
            v=verify(arr,r)
            if not v["ok"] or r["status"] not in ("unique","infinite","none","overflow"):
                excluded.append(dict(row=j,status=r["status"],diagnostic=v.get("diagnostic")))
                continue
            solved=int(r["status"]!="overflow")
            report["verified"]+=1;report["preview_agrees"]+=int(bool(solved)==preview[j])
            actual.append(dict(row=j,features=features[j],status=r["status"],completed=solved,
                peak_bits=completed_widths(r,arr),calls=r["calls"],preview=preview[j]))
        s={k["completed"] for k in actual}
        report["sources"]+=1;report["both_actual_outcomes"]+=int(s=={0,1});report["excluded"]+=len(excluded)
        hv=next((v["completed"] for v in actual if v["row"]==height),None)
        report["height_loss_with_rescue"]+=int(hv==0 and 1 in s)
        rows.append(dict(id=x["id"],family=x["family"],unit=unit,height=height,visited=[r["row"] for r in actual],
                         all_candidates=len(features),branches=actual,excluded=excluded))
        print(json.dumps([x["id"],len(actual),sorted(s)]),flush=True)
    atom(a.out,dict(screen_sha256=sha256(p).hexdigest(),source_ranges=[a.lo,a.hi],seed=a.seed,results=report,
        records=rows,cpu_seconds=process_time()-c))
    print(json.dumps(report))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,default=1);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    for k in ("lo","hi"):p.add_argument("--"+k,type=int,required=True)
    for k in ("out","screen"):p.add_argument("--"+k,type=Path,required=True)
    run(p.parse_args())

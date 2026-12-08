"""Calibrate an answerability gate on development only and score sealed stories."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from time import perf_counter, process_time

import torch

from audit_neural_transfer_story import physical, exact_offline
from train_neural_transfer_story_scope import load_model, score_text
from vm_neural_transfer_scope_data import development_rows


def scored(rows, model):
    seen=set(); out=[]
    for r in rows:
        if r["id"] in seen:
            raise ValueError("duplicate sealed story")
        seen.add(r["id"])
        if r["status"] not in ("unique","unknown"):
            raise ValueError("unrecognized eligibility")
        text=r["text"]
        if r["status"]=="unique" and r.get("plan") is not None:
            _,nums=physical(r)
            y,_=exact_offline(nums,r["plan"])
            if y!=r["answer"]:
                raise ValueError("sealed arithmetic key does not replay")
        if r["status"]=="unknown" and (r.get("plan") is not None or r.get("answer") is not None):
            raise ValueError("unknown example has top-level answer")
        q=score_text(model,text)
        margin=float(q["support_margin"])
        probability=float(q["support_probability"])
        if not isfinite(margin) or not 0<=probability<=1:
            raise ValueError("invalid transfer confidence")
        out.append(dict(id=r["id"],parent=r["parent"],family=r["family"],
                        supported=r["status"]=="unique",support_margin=margin,support_probability=probability))
    return out


def calibration(rows):
    supported=[r["support_margin"] for r in rows if r["supported"]]
    unknown=[r["support_margin"] for r in rows if not r["supported"]]
    if not supported or not unknown:
        raise ValueError("dev requires both states")
    # Strict greater-than yields zero development false accepts at and above max.
    return max(0.,max(unknown))


def assess(rows, threshold):
    out=defaultdict(Counter); pairs=defaultdict(list); by_parent=defaultdict(list); flags=[]
    for r in rows:
        score=r["support_margin"]; gold=r["supported"]
        accepted=score>threshold
        for key in ("total",r["family"]):
            out[key].update(rows=1,supported=gold,unknown=not gold,accuracy_count=accepted==gold,
                            accepted=accepted,true_accept=accepted and gold,
                            false_accept=accepted and not gold, false_refuse=gold and not accepted,
                            brier_sum=(r["support_probability"]-gold)**2)
            pairs[key].append((r["parent"],accepted==gold,gold,score))
        by_parent[r["parent"]].append((accepted==gold,gold,score));flags.append({**r,"accepted":accepted})
    proper_pairs=[z for z in by_parent.values() if len(z)==2 and z[0][1]!=z[1][1]]
    compare=lambda z: (z[0][2]-z[1][2])*(1 if z[0][1] else -1)
    return dict(by_family=out,
        pair_count=len(proper_pairs),pair_both_correct=sum(all(v[0] for v in z) for z in proper_pairs),
        pair_score_order_correct=sum(compare(z)>0 for z in proper_pairs),
        pair_score_tied=sum(compare(z)==0 for z in proper_pairs), threshold=threshold,
        details=flags)


def run(a):
    c,w=process_time(),perf_counter()
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1)
    model,cfg=load_model(a.weights)
    if cfg["seed"]!=a.seed:raise ValueError("wrong seed")
    d=development_rows(900+a.seed,parents=32)
    dr=scored(d,model)
    t=calibration(dr)
    raw=a.fixture.read_bytes()
    if sha256(raw).hexdigest()!=a.fixture_sha:
        raise ValueError("held text seal differs")
    held=json.loads(raw)["rows"]
    if len(held)!=a.expected_rows:raise ValueError("held text size differs")
    if {r["text"] for r in held}&{r["text"] for r in d}:
        raise ValueError("held/dev overlap")
    eval_=scored(held,model)
    z=dict(results={"dev_default":assess(dr,0.),"dev_calibrated":assess(dr,t),
                    "held_default":assess(eval_,0.),"held_calibrated":assess(eval_,t)},
           config=cfg,fixture_sha256=a.fixture_sha,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
           dev_sha256=sha256(json.dumps(d,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
           cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
           note="answerability only; thresholds never use held, no claim of solved stories")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    p=a.out.with_suffix(".tmp");p.write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+"\n");p.replace(a.out)
    print(json.dumps({k:v["by_family"]["total"] for k,v in z["results"].items()}))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--fixture-sha",required=True)
    p.add_argument("--expected-rows",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",choices=(1,),type=int,default=1)
    run(p.parse_args())

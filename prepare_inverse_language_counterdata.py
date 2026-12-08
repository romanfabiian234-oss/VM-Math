"""Preflight exact program and role coverage on counterfactual training pairs."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

from inverse_language_experiment import analyze, candidates, pack
from inverse_language_oracle_audit import digest, overlaps
from train_value_support_verifier import atom
from vm_inverse_language_training_data import cases as ordinary, negatives
from vm_inverse_language_counterdata import cases


def prepare(a):
    t=process_time();pending=cases();extra=ordinary("train")+negatives("train")
    held=json.loads(a.fixture.read_bytes());rows=[];groups=defaultdict(set)
    passed={}
    for r in pending:
        d=candidates(r,True)
        if not d["candidates"]:continue
        if r["status"]=="unique":
            n,_,work=analyze([r],True)
            if len(work)!=1:continue
            x=work[0];x.update(parent=r["parent"],pair_role="positive")
        else:
            x=pack(r,d,abstain=True);x.update(gold=len(d["candidates"]),parent=r["parent"],pair_role="negative")
        groups[r["parent"]].add(x["pair_role"])
        passed[r["id"]]=x
    groups={g for g,n in groups.items() if n=={"positive","negative"}}
    rows.extend(x for x in passed.values() if x["parent"] in groups)
    _,_,ref=analyze(extra,True);rows.extend(ref)
    ov=overlaps([("train",r["id"],r["text"]) for r in [*pending,*extra]]+
                [("held",r["id"],r["text"]) for r in held])
    hc,hd,_=analyze(held,True)
    out=dict(held_sha=sha256(a.fixture.read_bytes()).hexdigest(),training_candidates=len(rows),training_pairs=len(groups),
             source_digest=digest(pending),supplement_rows=len(ref),held_counts=hc,held_candidate_details=hd,
             overlap=ov,cpu_seconds=process_time()-t)
    atom(a.out,out);atom(a.train,{"rows":rows})
    bad=any(v for k,v in ov["near_mask_fourgram"]["counts"].items() if "held" in k) or any(
      any(s=="held" for s,_ in group) for group in ov["number_mask"]["examples"]+ov["exact"]["examples"])
    if len(groups)<75 or hc["positives"]!=12 or hc["covered"]<11 or hc["guard_accepts"]<8 or bad:
        raise ValueError("predeclared contrast scope/data gate unmet")
    print(json.dumps({k:v for k,v in out.items() if k not in ("held_candidate_details","overlap")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("fixture","out","train"):p.add_argument("--"+x,type=Path,required=True)
    prepare(p.parse_args())

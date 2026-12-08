"""Screen only fit source IDs for a future permutation-consistency loss."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from audit_aggregate_width import Deny,key
from audit_fact_order import audited_swap
from learned_gsm_baseline import read
from train_constant_planner import prepare


def run(a):
    _,_,d,indices=prepare(a.gsm,include_source_ids=True)
    fit=indices["enhanced"]["train"]
    held=indices["enhanced"]["held"]
    if set(fit)&set(held): raise ValueError("mixed train and held IDs")
    source=read(a.gsm,"train")
    prior=Deny([source[i]["question"] for i in held]+[x["question"] for x in read(a.gsm,"test")])
    seen=Deny(())
    report=Counter();ops=Counter();data=[]
    for i,(_,_,annotated) in zip(fit,d["enhanced"]["train"],strict=True):
        r=source[i]
        try:
            new,n=audited_swap(r,True)
        except ValueError as e:
            report[e.args[0]]+=1
            continue
        s,sw=key(r["question"]),key(new)
        reason=prior.reason(s) or prior.reason(sw) or seen.reason(s) or seen.reason(sw)
        if reason:
            report[reason]+=1
            continue
        seen.add(s);seen.add(sw)
        ops[annotated[0][0]]+=1
        data.append(dict(source_id=i,original=r["question"],swapped=new,actions=n))
    raw=json.dumps(data,sort_keys=True,separators=(",",":")).encode()
    if a.private_out is not None:
        t=a.private_out.with_suffix(".tmp")
        t.write_bytes(raw);t.replace(a.private_out)
    return dict(fit_rows=len(fit),held_rows=len(held),filtered=len(data),operator_types=ops,rejections=report,
                train_manifest_sha256=sha256(raw).hexdigest(),
                mechanical_floor_passed=len(data)>=60 and sum(n>=10 for n in ops.values())>=3,
                scope="machine eligibility only; require independent equivalence review before fitting")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--private-out",type=Path)
    p.add_argument("--threads",type=int,default=1)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))

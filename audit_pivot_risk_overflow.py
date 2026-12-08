"""Recheck only certified 24-bit overflows under bounded step-only promotion."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_learned_scaled_gauss import packed
from learned_scaled_gauss import gauss
from pivot_risk_certificate import verify
from pivot_risk_data import cases
from pivot_risk_experiment import VALID,code_seal,model_picker,source_seal,unit_first
from pivot_risk_model import FEATURE_DIM,PivotRisk,select_height
from portable_optimizer import public_model
from train_value_support_verifier import atom


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c=process_time();all_rows=cases("held");by_id={z[0]:z for z in all_rows}
    base=json.loads(a.fixed.read_text())
    if base["seed"]!=a.seed or base["n"]!=len(all_rows) or base["seal"]!=source_seal(all_rows):
        raise ValueError("fixed record is not this sealed held cohort")
    if [q["id"] for q in base["details"]]!=[i for i,_,_ in all_rows]:
        raise ValueError("fixed audit order differs")
    digest=sha256(a.weights.read_bytes()).hexdigest()
    if base["weights_sha256"]!=digest:raise ValueError("fixed result uses different checkpoint")
    m=PivotRisk(FEATURE_DIM).eval();w,h=public_model(a.weights)
    if h["code"]!=code_seal():raise ValueError("not same frozen features")
    m.load_state_dict(w)
    _,b,ar,*_=load_stack(a.stack,a.seed)
    policy={"unit_first":None,"height":select_height,"learned":model_picker(m)};report=defaultdict(Counter)
    rows=[]
    for z in base["details"]:
        i=z["id"];_,f,q=by_id[i];flags={}
        for k,old in z["policies"].items():
            if old["status"]!="overflow" or not old["verified"]:continue
            t=perf_counter();xx=packed(q,24)
            y=gauss(*xx,b,ar,unit_first,state_select=policy[k],promote_to=30)
            duration=perf_counter()-t
            check=verify(xx,y)
            first=old["first_failure"]
            good=(len(y["promotions"])==1 and first is not None and
                  tuple(first[:3])==tuple(y["promotions"][0][:3]))
            if good:
                col=first[0]
                good=[tuple(p) for p in old["pivots"] if p[0]<=col]==[tuple(p) for p in y["pivots"] if p[0]<=col]
            m0=report[k];m0["attempts"]+=1;m0["same_prefix"]+=int(good)
            m0["verified"]+=int(check["ok"]);m0["solved"]+=int(good and check["ok"] and y["status"] in VALID)
            m0["calls"]+=y["calls"];m0["seconds"]+=duration
            flags[k]=dict(status=y["status"],same_prefix=good,verified=bool(check["ok"]),calls=y["calls"],
                          seconds=duration,promotions=y["promotions"],first_failure=y["failure"])
        if flags:rows.append(dict(id=i,family=f,policies=flags))
    atom(a.out,dict(seed=a.seed,seal=base["seal"],weights_sha256=digest,
        audit_sha256=sha256(a.fixed.read_bytes()).hexdigest(),counts=report,details=rows,cpu_seconds=process_time()-c))
    print(json.dumps(report))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,default=1);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    for k in ("out","fixed","weights"):p.add_argument("--"+k,type=Path,required=True)
    run(p.parse_args())

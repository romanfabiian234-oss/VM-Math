"""Matched integrated timing after exhaustive branch-cell attestation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_neural_adaptive_control import decode
from neural_adaptive_control_runtime import rollout
from train_neural_adaptive_control import load_router,predict
from train_value_support_verifier import atom
from verify_neural_adaptive_router_transitions import load_projected_router,predict_projected


def run(a):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    start=process_time()
    raw=a.fixture.read_bytes()
    if sha256(raw).hexdigest()!=a.fixture_sha:raise ValueError("sealed performance panel differs")
    rows=json.loads(raw)["rows"]
    model,meta=load_router(a.weights)
    if meta["seed"]!=a.seed:raise ValueError("wrong projected router seed")
    hybrid=load_projected_router(a.weights)
    _,backend,routes,*_=load_stack(a.stack,a.seed)
    methods={"soft":(model,predict),"projected":(hybrid,predict_projected)}
    expected_calls=None
    times={k:[] for k in methods}
    for i in range(6):
        modes=list(methods)
        if i%2:modes.reverse()
        for mode in modes:
            t=perf_counter()
            m,p=methods[mode]
            checks=0
            for row in rows:
                z=rollout(row,backend,routes,m,p,integer_only=True)
                if z["status"]!="halted" or [decode(v) for v in z["registers"]]!=row["final"]:
                    raise ValueError("integrated performance trial would change an output")
                checks+=z["branches"]
            if expected_calls not in (None,checks):raise ValueError("different benchmark work")
            expected_calls=checks
            elapsed=perf_counter()-t
            if i:times[mode].append(elapsed)
    results={k:dict(seconds=v,median_seconds=median(v),branch_checks=expected_calls)
             for k,v in times.items()}
    atom(a.out,dict(results=results,rows=len(rows),seed=a.seed,gate=True,cpu_seconds=process_time()-start,
                   fixture_sha256=a.fixture_sha,weights_sha256=sha256(a.weights.read_bytes()).hexdigest()))
    print(json.dumps(results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("fixture","weights","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--fixture-sha",required=True)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--seed",required=True,type=int,choices=(37,83))
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    run(p.parse_args())

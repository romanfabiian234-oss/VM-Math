"""Paired audit of the frozen notation weights after correcting lexical error reporting."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import torch

from audit_adaptive_rational_input import load_stack
from portable_optimizer import public_model
from train_math_adjacency import Adjacency,cases,seal,bench
from train_unary_rational import SignRole

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True,choices=(37,83));p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",type=int,default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);t=perf_counter();c=process_time()
    rows=cases();h,k=seal(rows)
    m=Adjacency().eval();u=SignRole().eval()
    weights,meta=public_model(a.weights);m.load_state_dict(weights)
    q=a.stack/f"neural-unary-rational-v1-{a.seed}-step400.npz"
    u.load_state_dict(public_model(q)[0])
    if meta["seal"]!=h or meta["seed"]!=a.seed or meta["input_unary_sha256"]!=sha256(q.read_bytes()).hexdigest():
        raise ValueError("mismatched checkpoint")
    st=load_stack(a.stack,a.seed)
    corrected=bench(rows,k,st,u.compiled(),m.compiled())
    # Confirm the reported production difference is exactly the rejection reason.
    from learned_math_adjacency import solve_notation
    s,*tail=st
    new=solve_notation("x=π",m.compiled(),s,u.compiled(),*tail)
    old=solve_notation("x=π",m.compiled(),s,u.compiled(),*tail,legacy_reason=True)
    assert new["result"] is old["result"] is None and new["status"]=="token" and old["status"]=="equation_bound"
    r=dict(seed=a.seed,seal=h,results=corrected,reason_comparison=[old["status"],new["status"]],
           weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
    a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(a.out)
    print(json.dumps(r))

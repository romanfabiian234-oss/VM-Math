"""Matched post-training lattice projection of learned directional weights."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter,process_time

import torch
from audit_hidden_rule_induction_reference import FiniteVersionSpace, evaluate_rule, grammar, lattice
from audit_neural_hidden_rule_radius3 import assess_radius3
from audit_neural_ordinal_extrapolation import forward_spot, measure, shell, targeted
from neural_hidden_rule_atom_projection import predict
from train_neural_hidden_rule_ordinal_atoms import load_model

ARMS=("float","scaled","power2")


@torch.no_grad()
def project(model,mode):
    """Do not use target coefficients, labels, or evaluation examples."""
    if mode not in ARMS:
        raise ValueError("unknown projection")
    m=deepcopy(model)
    if mode=="float":
        return m,{}
    # All input directions share one scale within each logits geometry; do
    # not quantize learned thresholds, biases, widths or temperatures.
    gr=m.guard_affine.weight[:,:2]
    rhs=m.right_affine.weight[:,:1]
    val=m.value_affine.weight[:,:2]
    changes={}
    for family,parts in (("predicate",(gr,rhs)),("value",(val,))):
        before=torch.cat([p.flatten() for p in parts])
        max_abs=float(before.abs().amax())
        if max_abs<=0 or not math.isfinite(max_abs):raise ValueError("invalid learned scale")
        scale=2.**round(math.log2(max_abs)) if mode=="power2" else max_abs
        offset=0
        bins=[]
        for p in parts:
            q=(p/scale).round().clamp(-1,1)
            bins.extend(int(x) for x in q.flatten())
            p.copy_(q*scale)
            offset+=p.numel()
        after=torch.cat([p.flatten() for p in parts])
        changes[family]=dict(scale=scale,directional_coefficients=offset,
            bins=bins,max_change=float((before-after).abs().amax()))
    return m.eval(),changes


def score(a):
    ct,wt=process_time(),perf_counter()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    original,cfg=load_model(a.weights)
    if cfg["seed"]!=a.seed:raise ValueError("original seed mismatch")
    raw=a.fixture.read_bytes()
    if sha256(raw).hexdigest()!=a.fixture_sha:raise ValueError("fixture seal differs")
    rows=json.loads(raw)["rows"]
    if len(rows)!=40:raise ValueError("unexpected regression panel")
    ref=FiniteVersionSpace(lattice(-3,3),grammar(),evaluate_rule)
    result={}
    for mode in ARMS:
        m,q=project(original,mode)
        local_ct,local_wt=process_time(),perf_counter()
        out=[measure(m,shell(r),r,True) for r in (8,16,32)]
        stress=[measure(m,targeted(r),r,False) for r in (64,128,256)]
        jobs=assess_radius3(rows,lambda q:predict(m,[q],input_bound=3)[0],ref)
        result[mode]=dict(projection=q,forward_parity=forward_spot(m),shells=out,stress=stress,
                          full_panel=jobs,internal_cpu_seconds=process_time()-local_ct,
                          internal_wall_seconds=perf_counter()-local_wt)
    z=dict(results=result,config=cfg,fixture_sha256=a.fixture_sha,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
           cpu_seconds=process_time()-ct,wall_seconds=perf_counter()-wt,
           scope="Experimental PTQ; frozen learned model, not retrained; no default changes.")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    p=a.out.with_suffix(".tmp")
    p.write_text(json.dumps(z,indent=2,allow_nan=False)+"\n"); p.replace(a.out)
    print(json.dumps({k:[(r["radius"],r["guard_exact"],r["value_exact"]) for r in q["shells"]]
                       for k,q in result.items()}))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--fixture-sha",required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    score(p.parse_args())

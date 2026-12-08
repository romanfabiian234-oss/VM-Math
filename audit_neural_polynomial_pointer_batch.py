"""Matched single-versus-batched frozen pointer-only throughput and parity."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import torch

from audit_neural_polynomial_pointer_address import (
    ROOT,FIXTURES,WEIGHTS,boundary_rows,independent_trace,load_graph,load_panel,seeds,
)
from learned_polynomial_pointer_batch import select_traces
from learned_polynomial_pointer_trace import select_trace
from portable_optimizer import public_model
from train_polynomial_pointer_compiler import Compiler,SCHEMA
from vm_math_affine_neural_expression import parser_for
from train_value_support_verifier import atom


def main(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    model_path=ROOT/f"checkpoints/neural-poly-pointer-v1-{a.arm}-{a.seed}-step350-weights.npz"
    h=sha256(model_path.read_bytes()).hexdigest()
    if h!=WEIGHTS[a.arm,a.seed]:
        raise ValueError("unexpected frozen pointer checkpoint")
    weights,meta=public_model(model_path)
    if (meta["schema"],meta["arm"],meta["seed"],meta["steps"])!=(SCHEMA,a.arm,a.seed,350):
        raise ValueError("unsupported pointer checkpoint provenance")
    model=Compiler(a.arm)
    model.load_state_dict(weights,strict=True)
    model.eval()
    syntax=parser_for(7 if a.seed==37 else 23)
    inventory=[]
    for k,(path,pin) in FIXTURES.items():
        for r in load_panel(ROOT/path,pin):
            if r["status"]=="ok":
                nodes=load_graph(r["expression"],syntax)
                seed,_=next(seeds(r,len(nodes),0,k))
                inventory.append((k,r["id"],nodes,seed))
    for r in boundary_rows():
        nodes=load_graph(r["expression"],syntax)
        seed,_=next(seeds(r,len(nodes),0,"boundary"))
        inventory.append(("boundary",r["id"],nodes,seed))
    if len(inventory)<32:
        raise ValueError("mixed throughput panel not populated")
    inv=sorted(inventory,key=lambda q:sha256((q[0]+":"+q[1]).encode()).digest())
    if a.smoke:
        inv=inv[:3]
    graphs=[r[2] for r in inv]
    addresses=[r[3] for r in inv]
    sizes=(1,4,8,16,32)

    def run(batch):
        if batch==0:
            return [select_trace(model,g,s) for g,s in zip(graphs,addresses,strict=True)]
        out=[]
        for i in range(0,len(graphs),batch):
            out.extend(select_traces(model,graphs[i:i+batch],addresses[i:i+batch]))
        return out

    # Tiny warm-up at all tested batch shapes, ignored by measurements.
    for n in sorted(set(sizes)|{0}):
        if n:
            select_traces(model,graphs[:n],addresses[:n])
        else:
            select_trace(model,graphs[0],addresses[0])
    reference=run(0)
    timing={str(batch):[] for batch in (0,*sizes)}
    failures={str(batch):[] for batch in (0,*sizes)}
    t=process_time()
    rounds=1 if a.smoke else 5
    for repeat in range(rounds):
        order=(0,*sizes)
        order=order[repeat%len(order):]+order[:repeat%len(order)]
        for batch in order:
            started=perf_counter()
            z=run(batch)
            timing[str(batch)].append(perf_counter()-started)
            if len(z)!=len(inv):
                raise ValueError("batch output lost address provenance")
            for i,(old,new) in enumerate(zip(reference,z,strict=True)):
                honest=independent_trace(graphs[i],new)==(new["status"]=="ok")
                if old!=new or not honest:
                    failures[str(batch)].append(dict(round=repeat,id=inv[i][1],family=inv[i][0],
                      proof_matches=honest,batch_status=new["status"],control_status=old["status"],
                      exact_actions=new.get("actions")==old.get("actions")))
    stats={n:dict(seconds=series,median_seconds=median(series),
                  graphs_per_second=len(inv)/median(series)) for n,series in timing.items()}
    baseline=stats["0"]["median_seconds"]
    for n,s in stats.items():
        s["speedup_vs_sequential"]=baseline/s["median_seconds"]
    parity=not any(failures.values())
    known_good=sum(o["status"]=="ok" for o in reference)
    gate=parity and known_good==len(inv) and (a.smoke or all(stats[str(n)]["speedup_vs_sequential"]>=1.15 for n in (8,16)))
    out=dict(arm=a.arm,seed=a.seed,checkpoint_sha256=h,fixture_sha256={k:v[1] for k,v in FIXTURES.items()},
             cases=len(inv),valid_proofs=known_good,rounds=rounds,math_alu_calls=0,parity=parity,gate=gate,
             timings=stats,issues=failures,cpu_seconds=process_time()-t,
             scope="whole pointer-only stage; excludes graph parsing, arithmetic, root solving and response latency")
    atom(a.out,out)
    if a.smoke and not gate:
        raise ValueError("batch smoke: selected trace disagrees")
    print(json.dumps({k:v for k,v in out.items() if k not in ("timings","issues")}))
    print(json.dumps({k:x["speedup_vs_sequential"] for k,x in stats.items()},sort_keys=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=("local","recurrent"),default="local")
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())

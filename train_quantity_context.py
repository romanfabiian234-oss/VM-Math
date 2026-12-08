"""Matched warm-start test of local quantity context vs global summary access."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from learned_arithmetic_chain import save
from learned_plan_reordering import row_loss
from learned_quantity_context import QuantityContext
from train_constant_planner import batch,prepare


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    entry=perf_counter()
    model,v,cfg=load_checkpoint(a.base)
    wanted=("reconciled",96)
    if (cfg.get("triplets"),cfg.get("triplet_width",96))!=wanted or any(
            cfg.get(k) for k in ("quantity_context_route","step_reading","paired_replay","support_route","operand_kind")):
        raise ValueError("expected original width-96 planner")
    v2,_,d,idx=prepare(a.gsm,include_source_ids=True)
    rows=d["enhanced"]["train"]
    if v!=v2 or set(idx["enhanced"]["train"])&set(idx["enhanced"]["held"]):
        raise ValueError("training scope differs")
    seed=cfg["seed"]
    torch.manual_seed(seed)
    net=QuantityContext(v,a.route)
    missing,extra=net.load_state_dict(model.state_dict(),strict=False)
    if list(extra) or set(missing)!={"span_gain","span_project.0.weight","span_project.0.bias",
                                    "span_project.1.weight","span_project.1.bias"}:
        raise ValueError("only fresh local-context parameters may be missing")
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00035)
    c=dict(cfg,quantity_context_route=a.route,quantity_context_radius=6,
           quantity_context_initial_sha256=sha256(a.base.read_bytes()).hexdigest(),
           quantity_context_fit_sha256=sha256(json.dumps(idx["enhanced"]["train"],separators=(",",":")).encode()).hexdigest(),
           quantity_context_new_parameters=sum(p.numel() for n,p in net.named_parameters() if n.startswith("span_")),
           quantity_context_threads=a.threads,quantity_context_steps=a.steps)
    a.out.mkdir(parents=True,exist_ok=True)
    ck=a.out/"resume.pt"
    if a.resume:
        z=torch.load(ck,weights_only=True,map_location="cpu")
        if not 0<z["step"]<=a.steps or z["contract"]!=c: raise ValueError("changed resume inputs")
        net.load_state_dict(z["model"]);optimizer.load_state_dict(z["optimizer"])
        old,hist=z["step"],z["history"]
    else:
        if ck.exists(): raise FileExistsError(ck)
        old,hist=0,[]
    start,cpu=perf_counter(),process_time()
    for step in range(old+1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([613813,seed,step]))
        ids=rng.integers(0,len(rows),32)
        x,p,m,o,l,r=batch(rows,ids)
        z,_,_,cube=net(x,p,m,o.shape[1],with_cube=True)
        loss=row_loss(z,cube,(o,l,r)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
        if step%100==0 or step==a.steps:
            item=dict(step=step,loss=float(loss.detach()),span_gain=float(net.span_gain.detach()))
            hist.append(item)
            save(ck,dict(step=step,contract=c,history=hist,model=net.state_dict(),optimizer=optimizer.state_dict()))
            print(json.dumps(item),flush=True)
    f=a.out/"weights.npz"
    with f.with_suffix(".tmp").open("wb") as z:
        np.savez_compressed(z,metadata=np.asarray(json.dumps(c,sort_keys=True)),vocab=np.asarray(v),
                            **{n:t.detach().numpy() for n,t in net.state_dict().items()})
    f.with_suffix(".tmp").replace(f)
    result=dict(config=c,steps=a.steps,starting_step=old,history=hist,
                weights_sha256=sha256(f.read_bytes()).hexdigest(),wall_seconds=perf_counter()-start,
                cpu_seconds=process_time()-cpu,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                elapsed_total_seconds=perf_counter()-entry)
    out=a.out/"result.tmp"
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n");out.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","gsm","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--route",choices=("local","global"),required=True)
    p.add_argument("--steps",type=int,default=600)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=650: p.error("bounded control comparison only")
    print(json.dumps(run(a),indent=2,allow_nan=False))

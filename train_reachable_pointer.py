"""Matched dampening of stale numeric-register supervision; never an inference change."""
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
from learned_gsm_baseline import read
from learn_reachable_pointer import row_loss_weighted,stale_labels
from neural_trace_corpus import annotation,mentions
from train_constant_planner import batch,prepare


def resume_totals(record):
    """Counters can be restored exactly from the portable checkpoint history."""
    h=record["history"]
    if not h or h[-1]["step"]!=record["step"]:
        raise ValueError("checkpoint timeline does not end at the saved step")
    last=[h[-1]["stale_register_targets"],h[-1]["all_register_targets"]]
    if any(type(x) is not int for x in last) or not 0<=last[0]<=last[1]:
        raise ValueError("invalid cumulative register totals")
    if record.get("totals",last)!=last:
        raise ValueError("native totals disagree with timeline")
    return last


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    before=perf_counter()
    model,v,base=load_checkpoint(a.base)
    vocab,constants,d,ids=prepare(a.gsm,include_source_ids=True)
    if v!=vocab or base.get("triplets")!="reconciled" or any(
        base.get(k) for k in ("paired_replay","step_reading","quantity_context_route","sibling_goal_training")):
        raise ValueError("expected original matched width-96 planner")
    rows=d["enhanced"]["train"]
    visible_rows=read(a.gsm,"train")
    indices=ids["enhanced"]["train"]
    if set(indices)&set(ids["enhanced"]["held"]):raise ValueError("fit split overlap")
    metadata=[]
    for j,(_,_,steps) in zip(indices,rows,strict=True):
        side=visible_rows[j]
        _,ref=annotation(side["question"],side["answer"],word_numbers=True,constants=constants)
        if len(steps)!=len(ref):raise ValueError("unexpected fit reference")
        metadata.append(([x for _,x in mentions(side["question"],words=True)],[z.result for z in ref]))
    seed=base["seed"];torch.manual_seed(seed);model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=.00035)
    control=1. if a.arm=="ordinary" else .15
    cfg=dict(base,reachable_pointer_training=a.arm,reachable_pointer_attenuation=control,
             reachable_pointer_seed=seed,reachable_pointer_steps=a.steps,reachable_pointer_threads=a.threads,
             initial_sha256=sha256(a.base.read_bytes()).hexdigest(),warm_lr=.00035,
             fit_pointer_source_sha256=sha256(json.dumps(indices,separators=(",",":")).encode()).hexdigest())
    a.out.mkdir(parents=True,exist_ok=True)
    path=a.out/"resume.pt"
    if a.resume:
        r=torch.load(path,weights_only=True,map_location="cpu")
        if r["contract"]!=cfg or not 0<r["step"]<=a.steps: raise ValueError("restarted profile differs")
        opt.load_state_dict(r["optimizer"]);model.load_state_dict(r["model"])
        first,h,totals=r["step"],r["history"],resume_totals(r)
    else:
        if path.exists():raise FileExistsError(path)
        first,h,totals=0,[],[0,0]
    start,cpu=perf_counter(),process_time()
    for step in range(first+1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([423708,seed,step]))
        jj=rng.integers(0,len(rows),32)
        cases=[rows[j] for j in jj]
        x,p,m,o,l,r=batch(cases,np.arange(32))
        z,left,right,cube=model(x,p,m,o.shape[1],with_cube=True)
        stale,n=stale_labels((z,left,right),cases,[metadata[j] for j in jj],constants,o.shape[1])
        loss=row_loss_weighted(z,cube,(o,l,r),stale,control)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        totals[0]+=int(stale.sum());totals[1]+=n
        if step%100==0 or step==a.steps:
            item=dict(step=step,loss=float(loss.detach()),stale_register_targets=totals[0],all_register_targets=totals[1])
            h.append(item);save(path,dict(step=step,contract=cfg,history=h,totals=totals,model=model.state_dict(),
                                         optimizer=opt.state_dict()))
            print(json.dumps(item),flush=True)
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),vocab=np.asarray(v),
                            **{n:t.detach().numpy() for n,t in model.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    result=dict(config=cfg,steps=a.steps,starting_step=first,history=h,totals=totals,
                weights_sha256=sha256(w.read_bytes()).hexdigest(),wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,elapsed_total_seconds=perf_counter()-before)
    f=a.out/"result.tmp";f.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n");f.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","gsm","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",choices=("ordinary","attenuated"),required=True)
    p.add_argument("--steps",type=int,default=450)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--resume",action="store_true")
    z=p.parse_args()
    if not 1<=z.steps<=550:p.error("bounded pilot only")
    print(json.dumps(run(z),indent=2,allow_nan=False))

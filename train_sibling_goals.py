"""Matched regular-sample and sibling-query fit; compare training-only contrast."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from compile_sibling_goal_training import ACCEPTED,strata_met
from learned_arithmetic_chain import save
from learned_plan_reordering import row_loss
from neural_sibling_goal_contrast import pair_likelihood
from train_constant_planner import batch,prepare


def load_panel(path,evidence,ids):
    raw=path.read_bytes()
    e=json.loads(evidence.read_text())
    x=json.loads(raw)
    c=Counter(r["family"] for r in x)
    keys=[r["source_id"] for r in x]
    if not e.get("fit_ready") or e.get("source_gate_sha256")!=ACCEPTED or not e.get("binding_review_sha256"):
        raise ValueError("did not pass reviewed balanced pointer gate")
    if sha256(raw).hexdigest()!=e["compiled_sha256"] or len(keys)!=len(set(keys)) or not set(keys)<=set(ids) or (
        not strata_met(c) or dict(c)!=e["strata"] or e["compiled_pairs"]!=len(x)):
        raise ValueError("compiled paired data violates sealed fit scope")
    return [r["forms"] for r in x],e


def samples(seed,step,ordinary,paired):
    rng=np.random.default_rng(np.random.SeedSequence([377291,seed,step]))
    indices=rng.integers(0,len(ordinary),24)
    twins=rng.integers(0,len(paired),4)
    return [ordinary[i] for i in indices]+[row for j in twins for row in paired[j]]


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    meta=perf_counter()
    model,v,cfg=load_checkpoint(a.base)
    want=(cfg.get("arm"),cfg.get("triplets"),cfg.get("triplet_width",96))
    if want!=("enhanced","reconciled",96) or any(cfg.get(k) for k in (
        "quantity_context_route","paired_replay","step_reading","support_route","operand_kind","sibling_goal_training")):
        raise ValueError("expected original fixed-width reconciled checkpoint")
    v2,_,data,ids=prepare(a.gsm,include_source_ids=True)
    if v2!=v or set(ids["enhanced"]["train"])&set(ids["enhanced"]["held"]):
        raise ValueError("wrong checkpoint or split")
    pair,e=load_panel(a.panel,a.evidence,ids["enhanced"]["train"])
    ordinary=data["enhanced"]["train"]
    seed=cfg["seed"]
    torch.manual_seed(seed)
    model.train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00035)
    c=dict(cfg,sibling_goal_training=a.arm,
           sibling_goal_corpus_sha256=e["compiled_sha256"],sibling_goal_bindings_sha256=e["binding_review_sha256"],
           initial_sha256=sha256(a.base.read_bytes()).hexdigest(),sibling_goal_steps=a.steps,sibling_goal_threads=a.threads,
           sibling_goal_weight=.3,sibling_goal_margin=.5,policy="24 checked authentic rows, four two-question stories, both arms",
           warm_lr=.00035,warm_optimizer="fresh AdamW")
    a.out.mkdir(parents=True,exist_ok=True)
    checkpoint=a.out/"resume.pt"
    if a.resume:
        z=torch.load(checkpoint,weights_only=True,map_location="cpu")
        if not 0<z["step"]<=a.steps or z["contract"]!=c: raise ValueError("changed resume contract")
        model.load_state_dict(z["model"]);optimizer.load_state_dict(z["optimizer"])
        old,hist=z["step"],z["history"]
    else:
        if checkpoint.exists(): raise FileExistsError(checkpoint)
        old,hist=0,[]
    t,cpu=perf_counter(),process_time()
    for step in range(old+1,a.steps+1):
        rows=samples(seed,step,ordinary,pair)
        x,p,m,o,l,r=batch(rows,np.arange(len(rows)))
        logits,_,_,cube=model(x,p,m,o.shape[1],with_cube=True)
        base=row_loss(logits,cube,(o,l,r)).mean()
        f=tuple(t[24:,0] for t in (o,l,r))
        rev=torch.arange(len(f[0]))^1
        swapped=tuple(z[rev] for z in f)
        contrast=pair_likelihood(logits[24:,0],cube[24:,0],f,swapped)
        objective=base+(.3 if a.arm=="contrast" else 0.)*contrast
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        if step%100==0 or step==a.steps:
            z=dict(step=step,ordinary_loss=float(base.detach()),sibling_margin=float(contrast.detach()))
            hist.append(z)
            save(checkpoint,dict(step=step,contract=c,history=hist,model=model.state_dict(),optimizer=optimizer.state_dict()))
            print(json.dumps(z),flush=True)
    p=a.out/"weights.npz"
    with p.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(c,sort_keys=True)),vocab=np.asarray(v),
                             **{n:t.detach().numpy() for n,t in model.state_dict().items()})
    p.with_suffix(".tmp").replace(p)
    result=dict(config=c,steps=a.steps,starting_step=old,history=hist,weights_sha256=sha256(p.read_bytes()).hexdigest(),
                wall_seconds=perf_counter()-t,cpu_seconds=process_time()-cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                elapsed_total_seconds=perf_counter()-meta)
    f=a.out/"result.tmp";f.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    f.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("base","gsm","panel","evidence","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--arm",choices=("ordinary","contrast"),required=True)
    p.add_argument("--steps",type=int,default=600)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=650: p.error("bounded matched pilot only")
    print(json.dumps(run(a),indent=2,allow_nan=False))

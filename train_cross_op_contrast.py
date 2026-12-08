"""Matched fine-tuning on certified same-quantity alternatives at the first action."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from operator import add,sub,mul,truediv
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import torch
import torch.nn.functional as F

from audit_constant_planner_external import load_checkpoint
from learned_arithmetic_chain import save
from learned_gsm_baseline import read
from learned_plan_reordering import row_loss
from neural_trace_corpus import annotation, mentions
from train_constant_planner import batch, prepare


OPS=(add,sub,mul,truediv)


def alternatives(a,b,official,outcomes):
    """Exclude undefined operations and any result already used by the checked trace."""
    inputs=((a,b),(b,a)) if official in (0,2) else ((a,b),)
    result=[]
    for i,f in enumerate(OPS):
        try:
            result.append(i!=official and all(f(x,y) not in outcomes for x,y in inputs))
        except ZeroDivisionError:
            result.append(False)
    return result


def catalog(path):
    vocab,constants,data,ids=prepare(path,include_source_ids=True)
    rows=data["enhanced"]["train"]
    source_ids=ids["enhanced"]["train"]
    if set(source_ids)&set(ids["enhanced"]["held"]):
        raise ValueError("overlapping data")
    src=read(path,"train")
    table=[]
    eligible=Counter()
    for i,(_,_,prog) in zip(source_ids,rows,strict=True):
        case=src[i]
        found=[x for _,x in mentions(case["question"],words=True)]+list(constants)
        _,trace=annotation(case["question"],case["answer"],word_numbers=True,constants=constants)
        step=trace[0]
        g=prog[0][0]
        a,b=found[step.left_slots[0]],found[step.right_slots[0]]
        wrong=alternatives(a,b,g,{x.result for x in trace})
        table.append(wrong)
        if any(wrong): eligible[g]+=1
    digest=sha256(json.dumps(list(zip(source_ids,table,strict=True)),
                            separators=(",",":")).encode()).hexdigest()
    if sum(eligible.values())<1500 or len(eligible)<4:
        raise ValueError("insufficient train-only negative coverage")
    return vocab,rows,torch.tensor(table),digest,dict(eligible)


def contrast(op,cube,gold,left,right,wrong,*,margin=.5):
    """One cross-plane hard contrast, preserving the original decoding order.

    For a fixed operation and matched observed quantities, subtract its best
    visible pair score. This keeps all joint scores anchored to the existing
    operation logits, rather than rewarding intrinsically sharper pair planes.
    """
    k=left.shape[-1]
    scores=cube[:,:4,:k,:k].flatten(2)
    sym=((gold==0)|(gold==2))[:,None,None]
    mask=left[:,:,None]&right[:,None,:]
    mask=(mask|(sym&mask.transpose(1,2))).flatten(1)
    scores=scores-scores.amax(-1,keepdim=True)
    pair_score=scores.masked_fill(~mask[:,None,:],-1e4).amax(-1)
    score=op[:,:4]+pair_score
    ref=score.gather(1,gold.clamp(0,3)[:,None]).squeeze(1)
    wrong=wrong&~F.one_hot(gold.clamp(0,3),num_classes=4).bool()
    eligible=(gold<4)&(gold>=0)&wrong.any(-1)&mask.any(-1)
    other=score.masked_fill(~wrong,-1e4).amax(-1)
    delta=F.softplus(margin+other-ref)
    return torch.where(eligible,delta,0.).sum()/eligible.sum().clamp_min(1)


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    t0=perf_counter()
    net,vocab,old=load_checkpoint(a.base)
    v,rows,negative,data_sha,coverage=catalog(a.gsm)
    if vocab!=v or old.get("triplets")!="reconciled" or old.get("paired_replay") or old.get("step_reading"):
        raise ValueError("expected compatible baseline")
    seed=old["seed"]
    torch.manual_seed(seed)
    c=dict(old,cross_op_contrast=a.arm,cross_op_label_sha256=data_sha,
           initial_sha256=sha256(a.base.read_bytes()).hexdigest(),
           warm_optimizer="fresh AdamW",warm_lr=.00035,
           cross_op_margin=.5,cross_op_weight=.4)
    a.out.mkdir(parents=True,exist_ok=True)
    resume=a.out/"resume.pt"
    opt=torch.optim.AdamW(net.parameters(),lr=.00035)
    if a.resume:
        b=torch.load(resume,weights_only=True,map_location="cpu")
        if not 0<b["step"]<=a.steps or b["contract"]!=c: raise ValueError("wrong resume")
        net.load_state_dict(b["model"]);opt.load_state_dict(b["optimizer"])
        first,history=b["step"],b["history"]
    else:
        if resume.exists(): raise FileExistsError(resume)
        first,history=0,[]
    net.train()
    start,cpu=perf_counter(),process_time()
    for j in range(first+1,a.steps+1):
        g=np.random.default_rng(np.random.SeedSequence([388197,seed,j]))
        ids=g.integers(0,len(rows),32)
        x,p,m,o,l,r=batch(rows,ids)
        z,_,_,cube=net(x,p,m,o.shape[1],with_cube=True)
        ordinary=row_loss(z,cube,(o,l,r)).mean()
        hard=contrast(z[:,0],cube[:,0],o[:,0],l[:,0],r[:,0],negative[ids])
        loss=ordinary+(.4 if a.arm=="linked" else 0.)*hard
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if j%100==0 or j==a.steps:
            k=dict(step=j,base_loss=float(ordinary.detach()),cross_op_loss=float(hard.detach()))
            history.append(k)
            save(resume,dict(step=j,model=net.state_dict(),optimizer=opt.state_dict(),contract=c,history=history))
            print(json.dumps(k),flush=True)
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(c,sort_keys=True)),vocab=np.asarray(v),
                            **{name:t.detach().numpy() for name,t in net.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    report=dict(config=c,steps=a.steps,starting_step=first,history=history,negative_coverage=coverage,
                weights_sha256=sha256(w.read_bytes()).hexdigest(),wall_seconds=perf_counter()-start,
                cpu_seconds=process_time()-cpu,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                elapsed_total_seconds=perf_counter()-t0)
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    tmp.replace(a.out/"result.json")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("base","gsm","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--arm",choices=("control","linked"),required=True)
    p.add_argument("--steps",type=int,default=600)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=850: p.error("bounded pilot only")
    print(json.dumps(run(a),sort_keys=True,indent=2,allow_nan=False))

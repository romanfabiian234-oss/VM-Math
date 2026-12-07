"""Matched-compute phase restart selection with an untouched final grouped split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import time

import torch
from torch.nn import functional as F

from group_phase import Phase,benchmark,tree_eval
from train import atomic_npz


def partitions(n, problem_seed=None):
    sub,a,b,y,train,table,meta=benchmark(n,problem_seed)
    g=torch.Generator().manual_seed(8321+n if problem_seed is None else problem_seed+6592)
    draw=torch.rand((n,n),generator=g)
    a1,b1=torch.minimum(a,b),torch.maximum(a,b)
    dev=train & (draw[a1,b1]<.18)
    return sub,a,b,y,train&~dev,dev,~train,table


def fit(n,seed,steps,split):
    sub,a,b,y,train,dev,test,_=split
    torch.manual_seed(seed)
    m=Phase(n,1)
    opt=torch.optim.Adam(m.parameters(),lr=.035)
    idx=torch.where(train)[0]
    g=torch.Generator().manual_seed(2099+seed)
    started=time.perf_counter(); cpu=time.process_time()
    for j in range(steps):
        k=idx[torch.randint(len(idx),(192,),generator=g)]
        loss=F.cross_entropy(m(a[k],b[k],sub[k]),y[k])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    r={"seed":seed,"steps":steps,"train_wall_s":time.perf_counter()-started,
       "train_cpu_s":time.process_time()-cpu}
    with torch.no_grad():
        q=m(a[dev],b[dev],sub[dev])
        r["dev_correct"]=int((q.argmax(-1)==y[dev]).sum())
        r["dev_loss"]=float(F.cross_entropy(q,y[dev]))
    return m,r


def eval_test(m,split):
    sub,a,b,y,_,_,test,table=split
    with torch.no_grad():
        q=m(a[test],b[test],sub[test])
        return {"test_correct":int((q.argmax(-1)==y[test]).sum()),
                "test_n":int(test.sum()),
                "deep_trees":[tree_eval(m,table,6,route) for route in ("greedy","latent","latent-project2")]}


def choose(candidates):
    # No test scores enter selection. Tie break explicit for reproducibility.
    return max(range(len(candidates)),
               key=lambda i:(candidates[i]["dev_correct"],-candidates[i]["dev_loss"],-i))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights-dir",type=Path)
    p.add_argument("--mod",type=int,default=61,choices=(17,31,61,127))
    p.add_argument("--steps",type=int,default=2400)
    p.add_argument("--problem-seed",type=int,help="New opaque ID permutation and pair grouping")
    args=p.parse_args()
    if not (100<=args.steps<=3200 and args.steps%4==0):
        p.error("steps must be divisible by four and between 100 and 3200")
    torch.set_num_threads(1)
    split=partitions(args.mod,args.problem_seed)
    result={"mod":args.mod,"problem_seed":args.problem_seed,"steps_per_arm":args.steps,"group_rule":"unordered operand pair across both ops and orientations",
            "train_n":int(split[4].sum()),"dev_n":int(split[5].sum()),"test_n":int(split[6].sum()),"replicates":[]}
    for seed in (7,23,47,71,83,107):
        single,one=fit(args.mod,seed,args.steps,split)
        models=[]; short=[]
        for rs in (seed,seed+109,seed+223,seed+307):
            m,r=fit(args.mod,rs,args.steps//4,split); models.append(m); short.append(r)
        win=choose(short)
        # Select first, then score all trained models for reproducible diagnostics.
        one.update(eval_test(single,split))
        for m,r in zip(models,short,strict=True):
            r.update(eval_test(m,split))
        result["replicates"].append({"anchor_seed":seed,"single":one,"restart_selected":win,"restarts":short})
        if args.weights_dir:
            for tag,r,m in [("long",one,single),*((f"short{i}",r,m) for i,(r,m) in enumerate(zip(short,models)))]:
                atomic_npz(args.weights_dir/(f"restart-{args.mod}-{args.problem_seed}-{seed}-{tag}.npz" if args.problem_seed is not None else f"restart-{args.mod}-{seed}-{tag}.npz"),
                           {"angle":m.angle.detach().numpy(),"meta":json.dumps({"schema":1,"seed":r["seed"],"mod":args.mod,"arm":tag})})
        result["peak_rss_mib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        args.out.write_text(json.dumps(result,indent=2)+"\n")
        print(seed,one["test_correct"],short[win]["test_correct"],result["test_n"],flush=True)


if __name__=="__main__":main()

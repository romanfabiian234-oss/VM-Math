"""Match predicted-only training against short, fading reference-state prefixes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from learned_arithmetic_chain import save
from learned_operation_triplets import triplet_loss
from train_constant_planner import batch,prepare


def cutoff(random,j,steps,variants,gold):
    """Whole-prefix sampling; transitions after the cut are model-predicted."""
    probability=max(0.,.65*(1-j/(.7*steps))) if variants else 0.
    length=((gold>=0)&(gold<4)).sum(1).numpy()
    # Keep an unanchored suffix wherever a reference has more than one action.
    bound=np.maximum(1,length-1)
    sample=1+(random.random(len(length))*bound).astype(np.int64)
    show=(random.random(len(length))<probability)&(length>1)
    return torch.from_numpy(sample*show),probability


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    net,v,c=load_checkpoint(a.base)
    voc,constants,panels=prepare(a.data)
    if c.get("triplets")!="reconciled" or c.get("support_route") or c["seed"]!=a.seed or v!=voc or [str(x) for x in constants]!=c["constants"]:
        raise ValueError("incompatible published starting model")
    if a.mode in ("whole","query"):
        from learned_query_rereader import QueryRereader
        reader=QueryRereader(v,a.mode)
        result=reader.load_state_dict(net.state_dict(),strict=False)
        added={k for k in reader.state_dict() if k.startswith("query_")}
        if set(result.missing_keys)!=added or result.unexpected_keys:
            raise ValueError("unexpected reader state")
        net=reader
    opt=torch.optim.AdamW(net.parameters(),lr=.00035)
    source_sha=sha256(a.base.read_bytes()).hexdigest()
    cfg=dict(**c,trajectory=a.mode,trajectory_lr=.00035,trajectory_total=a.steps,
             trajectory_base_sha256=source_sha)
    if a.mode in ("whole","query"):
        cfg["query_reread"]=a.mode
    a.out.mkdir(parents=True,exist_ok=True)
    checkpoint=a.out/"resume.pt"
    start=0
    history=[]
    if a.resume:
        old=torch.load(checkpoint,weights_only=True,map_location="cpu")
        if old["contract"]!=cfg or not 0<old["step"]<=a.steps:
            raise ValueError("wrong continuation")
        start=old["step"]
        history=old["history"]
        net.load_state_dict(old["model"])
        opt.load_state_dict(old["optimizer"])
    elif checkpoint.exists():
        raise FileExistsError(checkpoint)
    net.train()
    begin,cs=time.perf_counter(),time.process_time()
    data=panels["enhanced"]["train"]
    rows_changed,steps_changed=0,0
    for j in range(start+1,a.steps+1):
        r=np.random.default_rng(np.random.SeedSequence([18293,a.seed,j]))
        tok,p,m,g,l,b=batch(data,r.integers(0,len(data),c["batch"]))
        prefix,prob=cutoff(r,j,a.steps,a.mode=="prefix",g)
        rows_changed+=int((prefix>0).sum())
        steps_changed+=int(prefix.sum())
        context=(g,l,b,prefix) if bool(prefix.any()) else None
        op,_,_,cube=net(tok,p,m,g.shape[1],with_cube=True,anchored=context)
        loss=triplet_loss(op,cube,g,l,b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if j%100==0 or j==a.steps:
            info=dict(step=j,prefix_probability=prob,loss=float(loss.detach()),
                      offered_rows=rows_changed,offered_steps=steps_changed)
            history.append(info)
            save(checkpoint,dict(model=net.state_dict(),optimizer=opt.state_dict(),step=j,
                                 history=history,contract=cfg))
            print(json.dumps(info),flush=True)
    wall,cpu=time.perf_counter()-begin,time.process_time()-cs
    f=a.out/"weights.npz"
    np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),vocab=np.asarray(v),
                        **{k:x.detach().numpy() for k,x in net.state_dict().items()})
    return dict(config=cfg,training_rows=len(data),starting_step=start,steps=a.steps,history=history,
                wall_seconds=wall,cpu_seconds=cpu,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                weights_sha256=sha256(f.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=("predicted","prefix","whole","query"),required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--steps",type=int,default=700)
    p.add_argument("--threads",type=int,choices=(1,2,3),default=2)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 100<=a.steps<=1600:
        p.error("local training limit")
    print(json.dumps(run(a),indent=2))

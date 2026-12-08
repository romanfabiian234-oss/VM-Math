"""Train original trajectories, emphasizing mined or matched hard examples."""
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


def mix_ids(all_rows,n_target,batch_size,seed,step):
    r=np.random.default_rng(np.random.SeedSequence([712512,seed,step]))
    n_special=batch_size//4
    usual=r.integers(0,all_rows,batch_size-n_special).tolist()
    focus=r.integers(0,n_target,n_special).tolist()
    return usual,focus


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    model,v,cfg=load_checkpoint(a.base)
    torch.manual_seed(cfg["seed"])
    manifest=json.loads(a.manifest.read_text())
    base_hash=sha256(a.base.read_bytes()).hexdigest()
    if manifest["seed"]!=cfg["seed"] or manifest["baseline_sha256"]!=base_hash or manifest["used"]<30:
        raise ValueError("insufficient or unmatched manifest")
    shared,constants,panel,ids=prepare(a.data,include_source_ids=True)
    rows=panel["enhanced"]["train"]
    split=ids["enhanced"]["train"]
    if shared!=v or cfg["constants"]!=[str(x) for x in constants]:
        raise ValueError("input contract mismatch")
    mined,matched=manifest["mined_ids"],manifest["control_ids"]
    if len(mined)!=len(matched) or len(mined)!=manifest["used"] or (
           len(set(mined+matched))!=2*len(mined) or not set(mined+matched)<=set(split)):
        raise ValueError("invalid manifest membership")
    mapping={j:i for i,j in enumerate(split)}
    key="mined_ids" if a.mode=="mined" else "control_ids"
    special=[mapping[j] for j in manifest[key]]
    contract=dict(cfg,repair_curriculum=a.mode,repair_manifest_sha256=sha256(a.manifest.read_bytes()).hexdigest(),
                  repair_base_sha256=base_hash,repair_samples=len(special),repair_fraction=.25,repair_lr=.00035)
    opt=torch.optim.AdamW(model.parameters(),lr=.00035)
    model.train()
    a.out.mkdir(parents=True,exist_ok=True)
    ck=a.out/"resume.pt"
    history=[]
    start=0
    if a.resume:
        old=torch.load(ck,weights_only=True,map_location="cpu")
        if old["contract"]!=contract or not 0<old["step"]<=a.steps:
            raise ValueError("incompatible checkpoint")
        start=old["step"]
        history=old["history"]
        model.load_state_dict(old["model"])
        opt.load_state_dict(old["optimizer"])
    elif ck.exists():
        raise FileExistsError(ck)
    when,cs=time.perf_counter(),time.process_time()
    for j in range(start+1,a.steps+1):
        usual,focus=mix_ids(len(rows),len(special),cfg["batch"],cfg["seed"],j)
        tok,pos,vis,o,l,r=batch(rows,np.asarray(usual+[special[i] for i in focus]))
        op,_,_,cube=model(tok,pos,vis,o.shape[1],with_cube=True)
        loss=triplet_loss(op,cube,o,l,r)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if j%100==0 or j==a.steps:
            log=dict(step=j,loss=float(loss.detach()))
            history.append(log)
            save(ck,dict(model=model.state_dict(),optimizer=opt.state_dict(),step=j,
                         history=history,contract=contract))
            print(json.dumps(log),flush=True)
    wall,cpu=time.perf_counter()-when,time.process_time()-cs
    w=a.out/"weights.npz"
    np.savez_compressed(w,metadata=np.asarray(json.dumps(contract,sort_keys=True)),vocab=np.asarray(v),
                        **{k:t.detach().numpy() for k,t in model.state_dict().items()})
    return dict(config=contract,steps=a.steps,starting_step=start,history=history,wall_seconds=wall,
                cpu_seconds=cpu,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                weights_sha256=sha256(w.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","data","manifest","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--steps",type=int,default=550)
    p.add_argument("--threads",type=int,choices=(1,2,3),default=2)
    p.add_argument("--mode",choices=("mined","matched"),required=True)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 100<=a.steps<=1000:
        p.error("controlled pilot limits")
    print(json.dumps(run(a),indent=2))

"""Match single vs alternative checked topological-order exposure."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from audit_plan_reordering import MIN_TRAIN
from learned_arithmetic_chain import save
from learned_operation_triplets import OperationTriplets
from learned_plan_reordering import alternative,combined_loss
from train_constant_planner import batch,prepare

PIN="5a9074d86825ea34f04afaff3ddf546972b93a44b2f8d87a98f28fa3d0a1f559"


def panel(gsm):
    vocab,_,d,ids=prepare(gsm,include_source_ids=True)
    lt=d["enhanced"]["train"]
    v=[];aug=[]
    for i,r in enumerate(lt):
        alt=alternative(r[2])
        if alt is None:
            aug.append(r)
        else:
            aug.append((r[0],r[1],list(alt)))
            v.append(i)
    x=[(ids["enhanced"]["train"][j],tuple(aug[j][2])) for j in v]
    digest=sha256(json.dumps(x,separators=(",",":")).encode()).hexdigest()
    if len(v)<MIN_TRAIN or digest!=PIN:
        raise ValueError("not the sealed catalog of verified training alternatives")
    return vocab,lt,aug,np.asarray(v),digest


def get_batch(seed,j,all_rows,eligible):
    g=np.random.default_rng(np.random.SeedSequence([557307,seed,j]))
    return np.concatenate((g.integers(0,all_rows,24),eligible[g.integers(0,len(eligible),8)]))


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    entry=perf_counter()
    parent,v,c=load_checkpoint(a.base)
    if c.get("triplets")!="reconciled" or any(c.get(k) for k in (
         "paired_replay","step_reading","typed_quantity_supervision","authentic_rationale_observer","support_route","operand_kind")):
        raise ValueError("expected unchanged standard reconciled planner")
    v2,rows,alt,eligible,digest=panel(a.gsm)
    if v!=v2:
        raise ValueError("base vocabulary mismatch")
    seed=c["seed"]
    torch.manual_seed(seed)
    net=OperationTriplets(len(v),True,True)
    net.load_state_dict(parent.state_dict())
    opt=torch.optim.AdamW(net.parameters(),lr=.00035)
    c=dict(c,proof_schedule=a.arm,alternative_source_sha256=digest,
           policy="row normalized, commutative operands in both arms, 24 original + 8 eligible",
           initial_sha256=sha256(a.base.read_bytes()).hexdigest(),warm_optimizer="fresh AdamW",warm_lr=.00035)
    a.out.mkdir(parents=True,exist_ok=True)
    ck=a.out/"resume.pt"
    if a.resume:
        b=torch.load(ck,weights_only=True,map_location="cpu")
        if b["contract"]!=c or not 0<b["step"]<=a.steps:
            raise ValueError("inconsistent resume context")
        net.load_state_dict(b["model"]);opt.load_state_dict(b["optimizer"])
        first,history=b["step"],b["history"]
    else:
        if ck.exists():
            raise FileExistsError(ck)
        first,history=0,[]
    seen=set(eligible.tolist())
    net.train()
    start,cpu=perf_counter(),process_time()
    for j in range(first+1,a.steps+1):
        ids=get_batch(seed,j,len(rows),eligible)
        x,p,m,o,l,r=batch(rows,ids)
        _,_,_,u,k,w=batch(alt,ids)
        op,_,_,cube=net(x,p,m,o.shape[1],with_cube=True)
        mask=torch.tensor([i in seen for i in ids])
        loss=combined_loss(op,cube,(o,l,r),(u,k,w),mask,mixture=a.arm=="marginal")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if j%100==0 or j==a.steps:
            z=dict(step=j,loss=float(loss.detach()),rows_with_alternative=int(mask.sum()))
            history.append(z)
            save(ck,dict(step=j,model=net.state_dict(),optimizer=opt.state_dict(),contract=c,history=history))
            print(json.dumps(z),flush=True)
    result=dict(config=c,steps=a.steps,starting_step=first,history=history,
                wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                elapsed_total_seconds=perf_counter()-entry)
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(c,sort_keys=True)),vocab=np.asarray(v),
                            **{name:x.detach().numpy() for name,x in net.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    result["weights_sha256"]=sha256(w.read_bytes()).hexdigest()
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    tmp.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","gsm","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",choices=("single","marginal"),required=True)
    p.add_argument("--steps",type=int,default=850)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=1200:
        p.error("bounded experiment only")
    print(json.dumps(run(a),sort_keys=True,indent=2))

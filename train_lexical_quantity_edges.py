"""Train a tiny direct lexical-edge adapter around an otherwise frozen planner."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn

from audit_constant_planner_external import load_checkpoint
from audit_lexical_quantity_edges import features
from learned_arithmetic_chain import save
from learned_gsm_baseline import read
from learned_operation_triplets import triplet_loss
from train_constant_planner import MENTIONS,batch,prepare


def edges(text,arm):
    z,_=features(text)
    if len(z)>MENTIONS:raise ValueError("input exceeds mention budget")
    if arm=="rotated" and len(z)>2:z=z[1:]+z[:1]
    a=np.zeros((MENTIONS,2),np.float32)
    a[:len(z)]=np.asarray([(min(n,4)/4,p) for n,p in z],np.float32).reshape(-1,2)
    return a


class EdgeAdapter(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base.eval().requires_grad_(False)
        self.proj=nn.Linear(2,2,bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self,tok,p,m,steps,value,*,with_cube=False):
        z=2*self.proj(value).tanh()
        return self.base(tok,p,m,steps,with_cube=with_cube,first_pointer_bias=z)


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    start,cpu=perf_counter(),process_time()
    b,v,bconf=load_checkpoint(a.base)
    w,_,d,ids=prepare(a.gsm,include_source_ids=True)
    if (w!=v or bconf.get("triplets")!="reconciled" or any(bconf.get(k) for k in
            ("support_mode","operand_kind","step_reading","quantity_context_route","paired_replay","lexical_mode"))):
        raise ValueError("expected unmodified base")
    fit=d["enhanced"]["train"];ix=ids["enhanced"]["train"];vis=read(a.gsm,"train")
    if set(ix)&set(ids["enhanced"]["held"]):raise ValueError("fit/held overlap")
    value=torch.from_numpy(np.stack([edges(vis[i]["question"],a.arm) for i in ix]))
    if any(len(positions)!=len(features(vis[i]["question"])[0]) for i,(_,positions,_) in zip(ix,fit,strict=True)):
        raise ValueError("features not aligned with physical mentions")
    net=EdgeAdapter(b)
    opt=torch.optim.AdamW(net.proj.parameters(),lr=.012,weight_decay=.01)
    seed=bconf["seed"]
    contract=dict(version=1,seed=seed,arm=a.arm,steps=a.steps,threads=a.threads,
                  base_sha256=sha256(a.base.read_bytes()).hexdigest(),
                  fit_sha256=sha256(json.dumps(ix,separators=(",",":")).encode()).hexdigest())
    a.out.mkdir(parents=True,exist_ok=True)
    resume=a.out/"resume.pt"
    if a.resume:
        native=torch.load(resume,map_location="cpu",weights_only=True)
        if native["contract"]!=contract or not 0<native["step"]<=a.steps:raise ValueError("changed resume contract")
        net.proj.load_state_dict(native["model"]);opt.load_state_dict(native["optimizer"])
        prev,h=native["step"],native["history"]
    else:
        if resume.exists():raise FileExistsError(resume)
        prev,h=0,[]
    for step in range(prev+1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([3616028,seed,step]))
        it=rng.integers(0,len(fit),32)
        tok,p,m,o,l,r=batch(fit,it)
        z,_,_,cq=net(tok,p,m,1,value[it],with_cube=True)
        s=cq.shape[-1]
        loss=triplet_loss(z,cq,o[:,:1],l[:,:1,:s],r[:,:1,:s])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%100==0 or step==a.steps:
            item=dict(step=step,loss=float(loss.detach()),bias=net.proj.weight.detach().tolist())
            h.append(item)
            save(resume,dict(step=step,history=h,contract=contract,model=net.proj.state_dict(),optimizer=opt.state_dict()))
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(contract,sort_keys=True)),weight=net.proj.weight.detach().numpy())
    w.with_suffix(".tmp").replace(w)
    result=dict(config=contract,steps=a.steps,starting_step=prev,history=h,weights_sha256=sha256(w.read_bytes()).hexdigest(),
                wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out=a.out/"result.tmp";out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n");out.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("base","gsm","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--arm",choices=("aligned","rotated"),required=True)
    p.add_argument("--steps",type=int,default=350)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=400:p.error("short matched adapter pilot only")
    print(json.dumps(run(a),indent=2,allow_nan=False))

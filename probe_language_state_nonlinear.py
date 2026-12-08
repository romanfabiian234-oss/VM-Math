"""Parameter-matched linear factorization vs nonlinear first-operation readout."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_aggregate_width import Deny
from audit_constant_planner_external import load_checkpoint
from audit_quantity_role import load
from audit_rationale_blind import data_for
from learned_arithmetic_chain import save
from probe_language_operator_readout import first_features,structural
from train_constant_planner import prepare


class Correction(nn.Module):
    def __init__(self,w,mode):
        super().__init__()
        self.project=nn.Linear(w,48)
        self.final=nn.Linear(48,4)
        nn.init.zeros_(self.final.weight);nn.init.zeros_(self.final.bias)
        self.nonlin=mode=="gelu"

    def forward(self,h):
        z=self.project(h)
        if self.nonlin:z=F.gelu(z)
        y=self.final(z)
        return y-y.mean(-1,keepdim=True)


def runtime(net,head):
    def apply(x,p,m,s,_=None):
        ctx=net.planner_context(x,p,m)
        return net.rollout_context(ctx,m,s,first_operator_bias=head(net.initial(ctx[0])))
    return apply


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    wall,cpu=perf_counter(),process_time()
    net,v,old=load_checkpoint(a.base)
    words,_,d,ids=prepare(a.gsm,include_source_ids=True)
    if v!=words or old.get("triplets")!="reconciled" or set(ids["enhanced"]["train"])&set(ids["enhanced"]["held"]):
        raise ValueError("unexpected frozen base or split")
    fit,held=(d["enhanced"][x] for x in ("train","held"))
    with torch.no_grad():h,logit,y=first_features(net,fit)
    h=h.float();logit=logit.float()
    seed=old["seed"];torch.manual_seed(seed)
    model=Correction(h.shape[1],a.mode)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    contract=dict(version=1,seed=seed,arm=a.mode,num_params=sum(x.numel() for x in model.parameters()),
        steps=600,base_sha256=sha256(a.base.read_bytes()).hexdigest(),
        init_sha256=sha256(b"".join(t.detach().numpy().tobytes() for t in model.state_dict().values())).hexdigest(),
        ids_sha256=sha256(json.dumps(ids["enhanced"]["train"],separators=(",",":")).encode()).hexdigest())
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt"
    if a.resume:
        z=torch.load(cp,weights_only=True,map_location="cpu")
        if z["contract"]!=contract or not 1<=z["step"]<=600:raise ValueError("changed resume")
        model.load_state_dict(z["model"]);opt.load_state_dict(z["optimizer"]);oldstep,hist=z["step"],z["history"]
    else:
        if cp.exists():raise FileExistsError(cp)
        oldstep,hist=0,[]
    for step in range(oldstep+1,601):
        rng=np.random.default_rng(np.random.SeedSequence([61433,seed,step]))
        idx=rng.integers(0,len(y),96)
        correction=model(h[idx])
        loss=F.cross_entropy(logit[idx]+correction,y[idx])+.01*correction.square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%100==0:
            hist.append(dict(step=step,loss=float(loss.detach())))
            save(cp,dict(step=step,history=hist,contract=contract,model=model.state_dict(),optimizer=opt.state_dict()))
    paths=dict(held=held)
    role=load(Path("data/role-grounding-pairs.json"),Deny(()))[0]
    blind=load(Path("data/lexical-edge-blind-role.json"),Deny(()),pin="2c955303259a1d237a736c3cab2ee27b0967ba252bd6214d98dd37badba325a4",pairs=12)[0]
    for k,z in (("role",role),("lexical_blind",blind)):paths[k]=data_for(v,z)
    with torch.inference_mode():
        pred=(logit+model(h)).argmax(1)
        hold={k:structural(runtime(net,model),z) for k,z in paths.items()}
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(contract,sort_keys=True)),
                            **{k:t.detach().numpy() for k,t in model.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    res=dict(config=contract,held=hold,fit_rows=len(y),fit_operators=int(pred.eq(y).sum()),steps=600,history=hist,
             weights_sha256=sha256(w.read_bytes()).hexdigest(),wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu)
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(res,indent=2,allow_nan=False)+"\n");tmp.replace(a.out/"result.json")
    return res


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("gsm","base","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--mode",choices=("factor","gelu"),required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--resume",action="store_true")
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))

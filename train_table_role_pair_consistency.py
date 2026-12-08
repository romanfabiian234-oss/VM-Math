"""Matched continuation with optional invariance between plain and aliased names."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch.nn import functional as F

from learned_arithmetic_chain import save
from portable_optimizer import public_model,restore
from train_table_comparison_factor import FIT,HOLD,assemble,draw
from train_table_role_position import Locate,related,role_positions,verify

EXTRA=360
BASE_STEP=1200


def extend_alias(raw,many):
    data=related(raw,["double"]*len(raw[0]))
    if not many:return data
    r,c,_,p,_,_=data
    for i,(u,v,j) in enumerate(p):
        k=next(x for x in range(r.shape[1]) if x not in (u,v))
        c[i,(j+2)%c.shape[1]]=r[i,k]
    return data


def next_pair_sets():
    result={}
    for base_seed in (943111,943112):
        raw=draw(base_seed,512,16,11,True,HOLD)
        p=role_positions(raw[-1])
        for condition,tab in (("clean",raw),("double",extend_alias(raw,False)),("triple",extend_alias(raw,True)),
                              ("left",related(raw,["left"]*len(p))),("right",related(raw,["right"]*len(p)))):
            d=tuple(assemble(tab,*z) for z in ((0,0),(0,1),(1,0),(1,1)))
            result[f"{base_seed}:{condition}"]=(d,p,dict(
                n=512,inputs=sha256(b"".join(x.numpy().tobytes() for q in d for x in q[:4])).hexdigest(),
                labels=sha256(b"".join(x.numpy().tobytes() for q in d for x in q[4:])).hexdigest()))
    return result


def loc_loss(model,r,c,x,q,y,p,d):
    z,axes,op,_=model.fit_forward(r,c,x,q)
    slips=sum(F.cross_entropy(scores,p[:,j]) for j,scores in enumerate(axes))/3
    return F.binary_cross_entropy_with_logits(z,y.float())+.30*slips+.30*F.binary_cross_entropy_with_logits(op,d.float()),axes


def agreement(source,target):
    return sum(F.kl_div(t.log_softmax(1),s.detach().softmax(1),reduction="batchmean")
               for s,t in zip(source,target))/3


def run(cfg):
    torch.set_num_threads(cfg.threads);torch.set_num_interop_threads(1)
    t,c=perf_counter(),process_time()
    m=Locate()
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    cfg.out.mkdir(parents=True,exist_ok=True)
    cp=cfg.out/"resume.pt"
    contract=dict(version=1,seed=cfg.seed,arm=cfg.arm,from_step=BASE_STEP,steps=EXTRA,
                  base_weight_sha256=sha256(cfg.base_w.read_bytes()).hexdigest(),
                  base_optimizer_sha256=sha256(cfg.base_opt.read_bytes()).hexdigest(),
                  params=sum(p.numel() for p in m.parameters()))
    if cfg.resume:
        saved=torch.load(cp,weights_only=True,map_location="cpu")
        if saved["contract"]!=contract or not BASE_STEP<saved["step"]<=BASE_STEP+EXTRA:
            raise ValueError("wrong continuation state")
        start,h=saved["step"],saved["history"]
    elif not cp.exists():
        tmp=cfg.out/"base_restore.pt"
        if tmp.exists():tmp.unlink()
        restore(cfg.base_w,cfg.base_opt,tmp)
        saved=torch.load(tmp,weights_only=True,map_location="cpu")
        tmp.unlink()
        if saved["step"]!=BASE_STEP or saved["contract"]["seed"]!=cfg.seed or saved["contract"]["arm"]!="cell" or "training_tables" in saved["contract"]:
            raise ValueError("not the trained collision control")
        start,h=BASE_STEP,[]
    else:
        raise FileExistsError(cp)
    m.load_state_dict(saved["model"]);opt.load_state_dict(saved["optimizer"])
    for group in opt.param_groups:group["lr"]=.00075
    for i in range(start+1,BASE_STEP+EXTRA+1):
        rng=np.random.SeedSequence([943081,cfg.seed,i])
        s1,s2=rng.spawn(2)
        raw=draw(s1,32,4,3,False,FIT)
        modes=np.random.default_rng(s2).permutation(np.repeat(["left","right"],16))
        d1=assemble(raw)
        d2=assemble(related(raw,modes))
        u,a=loc_loss(m,*d1)
        v,b=loc_loss(m,*d2)
        kl=agreement(a,b)
        loss=(u+v)*.5 + (.4 if cfg.arm=="paired" else 0.)*kl
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if (i-BASE_STEP)%60==0:
            h.append(dict(step=i,loss=float(loss.detach()),pair_kl=float(kl.detach())))
            save(cp,dict(step=i,model=m.state_dict(),optimizer=opt.state_dict(),contract=contract,history=h))
    result=verify(m.eval(),next_pair_sets())
    w=cfg.out/"weights.npz";temp=w.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(contract,sort_keys=True)),
                            **{k:x.detach().numpy() for k,x in m.state_dict().items()})
    temp.replace(w)
    final=dict(config=contract,results=result,history=h,weights_sha256=sha256(w.read_bytes()).hexdigest(),
               wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
    temp=cfg.out/"result.tmp";temp.write_text(json.dumps(final,indent=2,allow_nan=False)+"\n");temp.replace(cfg.out/"result.json")
    print(json.dumps(final,indent=2,allow_nan=False))


def frozen(paths):
    torch.set_num_threads(1)
    out={}; hold=next_pair_sets()
    for path in paths:
        state,contract=public_model(path)
        if contract.get("arm")!="cell" or "training_tables" in contract:
            raise ValueError("must use the published collision control")
        model=Locate().eval();model.load_state_dict(state)
        out[str(contract["seed"])]=dict(weights_sha256=sha256(path.read_bytes()).hexdigest(),results=verify(model,hold))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=("paired","ordinary"))
    p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--base-w",type=Path);p.add_argument("--base-opt",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--resume",action="store_true")
    p.add_argument("--print-seals",action="store_true")
    p.add_argument("--baseline-files",nargs="+",type=Path)
    a=p.parse_args()
    if a.print_seals:print(json.dumps({k:v[-1] for k,v in next_pair_sets().items()},indent=2))
    elif a.baseline_files:print(json.dumps(frozen(a.baseline_files),indent=2,allow_nan=False))
    elif None in (a.arm,a.seed,a.out,a.base_w,a.base_opt):p.error("missing continuation parameters")
    else:run(a)

"""Use identical priors/fit batches with discourse equality channel aligned or erased."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch.nn import functional as F

from audit_adaptive_system_width import stack
from learned_arithmetic_chain import save
from portable_optimizer import public_model
from train_value_support_verifier import atom,document_hash,external,evaluate,seal_groups,threshold,training
from value_scope_verifier import ScopeSupport,scoped_features
from value_support_data import sample
from value_support_verifier import to_candidates

STEPS=560


@torch.inference_mode()
def scores(m,v,r,mode):
    x,q,_,n,e=scoped_features(r.text,r.names,v,mode); lat=to_candidates(r.rows,e)
    if not len(lat):return None,None,None
    p=m(*(torch.as_tensor(a[None]) for a in (x,q,lat)))[0]
    i=int(p.argmax())
    return float(p[i]),r.rows[i],tuple(n[j] for j in lat[i])


def fit(a,v,d,h):
    torch.manual_seed(a.seed)
    m=ScopeSupport(len(v));o=torch.optim.AdamW(m.parameters(),lr=.002)
    cfg=dict(version=1,seed=a.seed,mode=a.mode,steps=STEPS,vocab=v,splits=h,
             params=sum(q.numel() for q in m.parameters()),inputs={q:sha256(Path(q).read_bytes()).hexdigest()
             for q in ("value_scope_verifier.py","value_support_verifier.py","value_support_data.py",
                       "train_value_support_verifier.py",Path(__file__).name)})
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";start=0;history=[]
    if a.resume:
        z=torch.load(cp,map_location="cpu",weights_only=True)
        if z["contract"]!=cfg or not 0<z["step"]<=STEPS:raise ValueError("resume mismatch")
        m.load_state_dict(z["model"]);o.load_state_dict(z["optimizer"]);start=z["step"];history=z["history"]
    elif cp.exists():raise FileExistsError(cp)
    c=process_time();t=perf_counter()
    for j in range(start+1,STEPS+1):
        _,q,z,y,hard=training(a.seed,j,v)
        rows=[r for i in range(3) for r in sample(a.seed,j*3+i,"train")]
        x=torch.as_tensor(np.asarray([scoped_features(r.text,r.names,v,a.mode)[0] for r in rows]))
        p=m(x,q,z);ix=torch.arange(len(y));ok=y.ge(0);ref=p[ix,y.clamp(min=0)]
        neg=z[...,0].ge(0);neg[ix[ok],y[ok]]=False
        contrast=F.softplus(1-ref[ok]+p[ix[ok],hard[ok]]).mean()
        loss=F.softplus(-ref[ok]).mean()+.70*F.softplus(p[neg]).mean()+.8*contrast
        o.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
        if j%80==0:
            history.append(dict(step=j,loss=float(loss.detach()),rank=float(contrast.detach())))
            save(cp,dict(step=j,model=m.state_dict(),optimizer=o.state_dict(),history=history,contract=cfg))
            print(json.dumps(history[-1]),flush=True)
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:z.detach().numpy() for k,z in m.state_dict().items()})
    tmp.replace(w)
    m.eval();core=stack(a.seed,a.stack);dev=list(zip(d["dev"],[scores(m,v,r,a.mode) for r in d["dev"]]))
    th=threshold(dev);rs={k:evaluate(p,[scores(m,v,r,a.mode) for r in p],th,core) for k,p in d.items()}
    atom(a.out/"result.json",dict(config=cfg,history=history,threshold=th,results=rs,
         weights_sha256=sha256(w.read_bytes()).hexdigest(),cpu_seconds=process_time()-c,wall_seconds=perf_counter()-t))
    print(json.dumps({k:z["counts"] for k,z in rs.items()}))


def held(a,v):
    c=process_time();raw=a.fixture.read_bytes();rows=external(raw,v);core=stack(a.seed,a.stack);rs={};fits={}
    for mode,w in (("erased",a.erased),("aligned",a.aligned)):
        st,k=public_model(w);p=json.loads((w.parent/"result.json").read_text())
        if (k["seed"],k["mode"],k["vocab"])!=(a.seed,mode,v) or p["config"]!=k:raise ValueError("paired state mismatch")
        m=ScopeSupport(len(v)).eval();m.load_state_dict(st);th=p["threshold"]
        rs[mode]=evaluate(rows,[scores(m,v,r,mode) for r in rows],th,core)
        fits[mode]=dict(sha256=sha256(w.read_bytes()).hexdigest(),threshold=th)
        if mode=="aligned":
            for n in ("erased",):
                rs["aligned_eval_"+n]=evaluate(rows,[scores(m,v,r,n) for r in rows],th,core)
    atom(a.out,dict(seed=a.seed,fits=fits,results=rs,cpu_seconds=process_time()-c,
         fixture_sha=sha256(raw).hexdigest(),gold_sha=document_hash([r.gold for r in rows])))
    print(json.dumps({k:z["counts"] for k,z in rs.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,default=1);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--mode",choices=("erased","aligned"))
    for k in ("fixture","erased","aligned"):p.add_argument("--"+k,type=Path)
    p.add_argument("--resume",action="store_true");a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    v,d,h=seal_groups()
    if a.fixture:
        if a.erased is None or a.aligned is None:p.error("need matched states")
        held(a,v)
    elif a.mode is None:p.error("need mode")
    else:fit(a,v,d,h)

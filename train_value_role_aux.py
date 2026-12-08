"""Match new initialization/geometry; change supervision of physical role addresses only."""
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
from train_value_mixture import batch,sets
from train_value_scope_verifier import scores
from train_value_support_verifier import atom,document_hash,evaluate,external,threshold
from value_mixture_data import vocabulary
from value_role_aux import RoleAux,role_auxiliary
from value_word_binder import pointer_mask

N=850


def fit(a,v,panels,keys):
    torch.manual_seed(a.seed)
    m=RoleAux(len(v));o=torch.optim.AdamW(m.parameters(),lr=.0014)
    cfg=dict(version=1,seed=a.seed,mode=a.mode,steps=N,vocab=v,seal=keys,
             params=sum(q.numel() for q in m.parameters()),code={f:sha256(Path(f).read_bytes()).hexdigest() for f in
             ("value_role_aux.py","train_value_mixture.py","value_mixture_data.py","value_scope_verifier.py",Path(__file__).name)})
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";history=[];start=0
    if a.resume:
        z=torch.load(cp,weights_only=True,map_location="cpu")
        if z["contract"]!=cfg or not 0<z["step"]<=N:raise ValueError("resume mismatch")
        m.load_state_dict(z["model"]);o.load_state_dict(z["optimizer"]);start=z["step"];history=z["history"]
    elif cp.exists():raise FileExistsError(cp)
    c=process_time();t=perf_counter()
    for j in range(start+1,N+1):
        x,q,z,y=batch(a.seed,j,v,"mixed_hard");p,s=m.forward_with_roles(x,q,z)
        i=torch.arange(len(y));ok=y.ge(0);pos=p[i[ok],y[ok]]
        neg=torch.ones_like(p,dtype=torch.bool);neg[i[ok],y[ok]]=False
        ix=z[i,y.clamp(min=0)]
        bare=x%len(v);rm=pointer_mask(torch.where(bare.eq(4),1,torch.where(bare.eq(5),2,0)))
        extra=role_auxiliary(s,ix,ok,rm)
        loss=F.softplus(-pos).mean()+F.softplus(p[neg]).mean()+.4*F.cross_entropy(p[ok],y[ok])+(0.50 if a.mode=="aux" else 0.0)*extra
        o.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);o.step()
        if j%170==0:
            history.append(dict(step=j,loss=float(loss.detach()),role_loss=float(extra.detach())))
            save(cp,dict(step=j,contract=cfg,model=m.state_dict(),optimizer=o.state_dict(),history=history))
            print(json.dumps(history[-1]),flush=True)
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:z.detach().numpy() for k,z in m.state_dict().items()})
    tmp.replace(w)
    core=stack(a.seed,a.stack);m.eval()
    p={k:[scores(m,v,r,"aligned") for r in rows] for k,rows in panels.items()}
    th=threshold(list(zip(panels["dev"],p["dev"])))
    rs={k:evaluate(rows,p[k],th,core) for k,rows in panels.items()}
    atom(a.out/"result.json",dict(config=cfg,history=history,threshold=th,results=rs,
        weights_sha256=sha256(w.read_bytes()).hexdigest(),cpu_seconds=process_time()-c,wall_seconds=perf_counter()-t))
    print(json.dumps({k:v["counts"] for k,v in rs.items()}))


@torch.inference_mode()
def independent(a,v):
    c=process_time();raw=a.fixture.read_bytes();d=json.loads(raw)
    if len(d)!=16 or len({r["id"] for r in d})!=16:raise ValueError("independent fixture")
    rs=external(json.dumps([dict(r,id=f"RV{i:02}") for i,r in enumerate(d,1)]).encode(),v)
    core=stack(a.seed,a.stack);o={};weights={}
    for k,p in (("no_aux",a.control),("aux",a.aux)):
        s,h=public_model(p);meta=json.loads((p.parent/"result.json").read_text())
        if h!=meta["config"] or (h["mode"],h["seed"],h["vocab"])!=(k,a.seed,v):raise ValueError("fit mismatch")
        m=RoleAux(len(v)).eval();m.load_state_dict(s);th=meta["threshold"]
        out=evaluate(rs,[scores(m,v,r,"aligned") for r in rs],th,core)
        for row,note in zip(d,out["notes"]):note["id"]=row["id"]
        o[k]=out;weights[k]=dict(weights_sha256=sha256(p.read_bytes()).hexdigest(),threshold=th)
    atom(a.out,dict(seed=a.seed,fixture_hash=sha256(raw).hexdigest(),span_hash=document_hash([r.gold for r in rs]),
         weights=weights,results=o,cpu_seconds=process_time()-c))
    print(json.dumps({k:v["counts"] for k,v in o.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,default=1);p.add_argument("--mode",choices=("no_aux","aux"))
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--resume",action="store_true")
    for k in ("out","fixture","control","aux"):p.add_argument("--"+k,type=Path)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);v=vocabulary()
    if a.fixture:
        if any(k is None for k in(a.out,a.control,a.aux)):p.error("need both matched arms")
        independent(a,v)
    elif any(k is None for k in(a.out,a.mode)):p.error("need fit args")
    else:fit(a,v,*sets(v))

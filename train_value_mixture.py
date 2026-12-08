"""Matched roster-trained role verifier with vs without off-role hard negatives."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch.nn import functional as F

from audit_adaptive_system_width import stack
from audit_value_scope_proposals import typed_lattice
from learned_arithmetic_chain import save
from portable_optimizer import public_model
from train_value_scope_verifier import scores
from train_value_support_verifier import atom,document_hash,evaluate,external,threshold
from value_mixture_data import fit_set,render,vocabulary
from value_scope_verifier import ScopeSupport,scoped_features
from value_support_verifier import to_candidates

N=700
WIDTH=8
BATCH=12


def sets(v):
    panels={s:[r for i in range(64) for r in render(746197,i,s)] for s in
            ("dev","transfer_event","transfer_roles")}
    res={};known={}
    for name,rows in panels.items():
        ss=[]
        for r in rows:
            rr=typed_lattice(r,v)
            if r.gold and r.gold not in rr.rows:raise ValueError("gold outside unconstrained lattice")
            if r.gold and not rr.rows:raise ValueError("empty positives")
            ss.append(rr)
        cues=sorted({r.names for r in ss})
        if any(set(cues)&v for v in known.values()):raise ValueError("cross-fold anchor pair leakage")
        known[name]=set(cues);res[name]=ss
    seal={s:document_hash([r.__dict__ for r in q]) for s,q in res.items()}
    return res,seal


def batch(seed,j,v,mode):
    raw=[r for i in range(BATCH//2) for r in render(seed,j*(BATCH//2)+i,"fit")]
    xx=[];qq=[];pp=[];yy=[]
    for i,r in enumerate(raw):
        x,q,k,n,e=scoped_features(r.text,r.names,v,"aligned")
        z=fit_set(r,k,n,e,mode,seed,j,i,WIDTH)
        if len(z)!=WIDTH:raise ValueError((i,j,len(z),"unequal candidate budget"))
        y=z.index(r.gold) if r.gold else -1
        xx.append(x);qq.append(q);pp.append(to_candidates(z,e));yy.append(y)
    return tuple(torch.as_tensor(np.asarray(t)) for t in (xx,qq,pp,yy))


def fit(a,v,d,s):
    torch.manual_seed(a.seed)
    m=ScopeSupport(len(v));o=torch.optim.AdamW(m.parameters(),lr=.0015)
    cfg=dict(seed=a.seed,mode=a.mode,version=1,steps=N,width=WIDTH,params=sum(q.numel() for q in m.parameters()),
        vocab=v,data=s,code={q:sha256(Path(q).read_bytes()).hexdigest()
            for q in ("value_mixture_data.py","value_scope_verifier.py","value_support_verifier.py",Path(__file__).name)})
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";start=0;history=[]
    if a.resume:
        z=torch.load(cp,map_location="cpu",weights_only=True)
        if z["contract"]!=cfg or not 0<z["step"]<=N:raise ValueError("resume contract mismatch")
        m.load_state_dict(z["model"]);o.load_state_dict(z["optimizer"]);start=z["step"];history=z["history"]
    elif cp.exists():raise FileExistsError(cp)
    c=process_time();clock=perf_counter()
    for j in range(start+1,N+1):
        x,q,z,y=batch(a.seed,j,v,a.mode);p=m(x,q,z);k=torch.arange(len(y))
        ok=y.ge(0);base=p[k[ok],y[ok]]
        neg=torch.ones_like(p,dtype=torch.bool);neg[k[ok],y[ok]]=False
        l=F.softplus(-base).mean()+F.softplus(p[neg]).mean()+.4*F.cross_entropy(p[ok],y[ok])
        o.zero_grad(set_to_none=True);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),.9);o.step()
        if j%100==0:
            history.append(dict(step=j,loss=float(l.detach())))
            save(cp,dict(step=j,model=m.state_dict(),optimizer=o.state_dict(),history=history,contract=cfg))
            print(json.dumps(history[-1]),flush=True)
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:z.detach().numpy() for k,z in m.state_dict().items()})
    tmp.replace(w)
    core=stack(a.seed,a.stack);m.eval()
    p={k:[scores(m,v,r,"aligned") for r in rows] for k,rows in d.items()}
    th=threshold(list(zip(d["dev"],p["dev"])))
    results={k:evaluate(rows,p[k],th,core) for k,rows in d.items()}
    atom(a.out/"result.json",dict(config=cfg,history=history,threshold=th,results=results,
        weights_sha256=sha256(w.read_bytes()).hexdigest(),cpu_seconds=process_time()-c,wall_seconds=perf_counter()-clock))
    print(json.dumps({k:z["counts"] for k,z in results.items()}))


@torch.inference_mode()
def independent(a,v):
    c=process_time();raw=a.fixture.read_bytes();d=json.loads(raw)
    if [r["id"] for r in d]!=[f"VM{i:02}" for i in range(1,17)]:raise ValueError("fresh test IDs")
    scope=external(json.dumps([dict(k,id=f"RV{i:02}") for i,k in enumerate(d,1)]).encode(),v)
    core=stack(a.seed,a.stack);rs={};states={}
    for k,p in (("role_restricted",a.restricted),("mixed_hard",a.mixed)):
        st,meta=public_model(p);report=json.loads((p.parent/"result.json").read_text())
        if report["config"]!=meta or (meta["seed"],meta["mode"],meta["vocab"])!=(a.seed,k,v):raise ValueError("not matched")
        m=ScopeSupport(len(v)).eval();m.load_state_dict(st);th=report["threshold"]
        outcomes=evaluate(scope,[scores(m,v,r,"aligned") for r in scope],th,core)
        for row,note in zip(d,outcomes["notes"]):note["id"]=row["id"]
        rs[k]=outcomes;states[k]=dict(sha256=sha256(p.read_bytes()).hexdigest(),threshold=th)
    atom(a.out,dict(seed=a.seed,fixture=sha256(raw).hexdigest(),spans=document_hash([r.gold for r in scope]),
         models=states,results=rs,cpu_seconds=process_time()-c))
    print(json.dumps({k:z["counts"] for k,z in rs.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--mode",choices=("role_restricted","mixed_hard"))
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    for k in ("out","fixture","restricted","mixed"):p.add_argument("--"+k,type=Path)
    p.add_argument("--resume",action="store_true");p.add_argument("--seal",action="store_true");a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);v=vocabulary();d,s=sets(v)
    if a.seal:
        for n in (37,83):
            for i in range(4):
                for m in ("role_restricted","mixed_hard"):batch(n,i,v,m)
        print(json.dumps(s))
    elif a.fixture:
        if any(q is None for q in (a.seed,a.out,a.restricted,a.mixed)):p.error("need both checkpoints")
        independent(a,v)
    elif any(q is None for q in (a.seed,a.out,a.mode)):p.error("need training arguments")
    else:fit(a,v,d,s)

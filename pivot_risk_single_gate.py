"""Causal single-column neural override with separately learned completion and cost."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_adaptive_rational_input import load_stack
from audit_learned_scaled_gauss import packed
from learned_arithmetic_chain import save
from learned_scaled_gauss import gauss
from pivot_risk_certificate import verify
from pivot_risk_experiment import code_seal,completed_widths,source_seal,unit_first
from pivot_risk_gate_data import fresh
from pivot_risk_model import FEATURE_DIM,FEATURES,candidate_features,select_height
from portable_optimizer import public_model
from train_value_support_verifier import atom,document_hash

N=320
THRESHOLDS=(.05,.10,.20,.35,.50)


class PivotHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(FEATURE_DIM,16),nn.Tanh())
        self.head=nn.Linear(16,2)

    def forward(self,x):
        return self.head(self.encoder(x))


def examples(shards):
    out=[];cap=FEATURES.index("eligible_count")
    for file in shards:
        d=json.loads(file.read_text())
        if d["config"]["code"]!=code_seal():raise ValueError("wrong original labels")
        for u in d["records"]:
            for q in u["frontiers"]:
                if q["col"]!=0 or q["excluded"]:continue
                b=q["branches"]
                if len(b)<2:continue
                if any(round(6*x["features"][cap])!=len(b) for x in b):continue
                if q["unit"] not in {z["row"] for z in b}:continue
                n=int(u["id"].split("/")[2])
                out.append(dict(id=u["id"],dim=n,family=u["family"],unit=q["unit"],height=q["height"],branches=b,
                                parent=u["id"].rsplit("/",1)[0]))
    if len({z["id"] for z in out})!=len(out):raise ValueError("duplicate source")
    return out


def batch(x):
    pack=[];match=[];ys=[];where=[]
    for u in x:
        b=u["branches"];at=len(pack)
        pack.extend(z["features"] for z in b);ys.extend(z["completed"] for z in b)
        where.extend([1/len(b)]*len(b))
        local=[]
        for (i,a),(j,c) in combinations(enumerate(b),2):
            if a["completed"] and c["completed"] and a["peak_bits"]!=c["peak_bits"]:
                local.append((at+i,at+j) if a["peak_bits"]<c["peak_bits"] else (at+j,at+i))
        match.extend((i,j,1/len(local)) for i,j in local)
    if not pack:raise ValueError("no in-scope training sources")
    a=torch.tensor(np.asarray(pack),dtype=torch.float32);b=torch.tensor(ys,dtype=torch.float32);w=torch.tensor(where)
    score=torch.tensor(match,dtype=torch.float32).reshape(-1,3)
    return a,b,w,score


def step(m,opt,x):
    a,b,w,match=x;s=m(a)
    complete=(F.binary_cross_entropy_with_logits(s[:,0],b,reduction="none")*w).sum()/w.sum()
    if len(match):
        i,j=match[:,:2].long().T
        risk=(F.softplus(s[j,1]-s[i,1])*match[:,2]).sum()/match[:,2].sum()
    else:risk=s[:,1].sum()*0
    total=complete+.55*risk
    opt.zero_grad(set_to_none=True);total.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    return float(complete.detach()),float(risk.detach())


@torch.inference_mode()
def order(m,indices,x):
    v=m(torch.as_tensor(x,dtype=torch.float32))
    probs=v[:,0].sigmoid().numpy();cost=v[:,1].numpy()
    if not np.isfinite(probs).all() or not np.isfinite(cost).all():raise ValueError("nonfinite rank")
    select=min(range(len(indices)),key=lambda i:(-round(float(probs[i]),2),-float(cost[i]),int(indices[i])))
    return int(indices[select]),{int(i):float(q) for i,q in zip(indices,probs)}


def oof(rows,seed):
    fitted=[];unavailable=[]
    for dim in (4,5,6):
        train=[d for d in rows if d["dim"]!=dim];dev=[d for d in rows if d["dim"]==dim]
        if not train or not dev:
            unavailable.append(dim);continue
        if set(d["parent"] for d in train)&set(d["parent"] for d in dev):raise ValueError("family parents overlap")
        torch.manual_seed(seed);m=PivotHeads();opt=torch.optim.AdamW(m.parameters(),lr=.005)
        x=batch(train)
        for _ in range(N):step(m,opt,x)
        m.eval()
        for d in dev:
            b=d["branches"];ids=[z["row"] for z in b]
            row,p=order(m,ids,[z["features"] for z in b]);control=d["unit"];by={q["row"]:q for q in b}
            diff=p[row]-p[control]
            fitted.append(dict(id=d["id"],parent=d["parent"],family=d["family"],dim=dim,
                proposes=row!=control,margin=diff,base=by[control]["completed"],candidate=by[row]["completed"],
                base_bits=by[control]["peak_bits"],candidate_bits=by[row]["peak_bits"]))
    def policy(th):
        switched=[q for q in fitted if q["proposes"] and q["margin"]>=th]
        wins=sum(q["candidate"]>q["base"] for q in switched)
        losses=sum(q["candidate"]<q["base"] for q in switched)
        parents=len({q["parent"] for q in switched})
        favorable=len({q["parent"] for q in switched if q["candidate"]>q["base"]})
        return dict(threshold=th,switches=len(switched),wins=wins,losses=losses,
                    source_parents=parents,winning_parents=favorable)
    records=[policy(t) for t in THRESHOLDS]
    eligible=[r for r in records if r["losses"]==0 and r["source_parents"]>=3 and r["winning_parents"]>=2]
    chosen=max(eligible,key=lambda z:(z["wins"],z["source_parents"],z["threshold"])) if eligible else policy(1.01)
    return chosen,records,fitted,unavailable


def fit(a):
    c=process_time()
    rows=examples(a.shards);pick,grid,d,unavailable=oof(rows,a.seed)
    torch.manual_seed(a.seed);m=PivotHeads();opt=torch.optim.AdamW(m.parameters(),lr=.005);x=batch(rows)
    cfg=dict(seed=a.seed,mode="single_causal_gate",version=1,steps=N,features=FEATURE_DIM,
        params=sum(p.numel() for p in m.parameters()),gate=pick,train_label_sha=[sha256(p.read_bytes()).hexdigest() for p in a.shards],
        held_seal=source_seal([(i,f,r) for i,f,r,_ in fresh()]),
        code=sha256(Path(__file__).read_bytes()).hexdigest(),source_code=code_seal())
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";log=[];start=0
    if a.resume:
        h=torch.load(cp,weights_only=True,map_location="cpu")
        if h["contract"]!=cfg or not 0<h["step"]<=N:raise ValueError("different gate resume contract")
        m.load_state_dict(h["model"]);opt.load_state_dict(h["optimizer"]);log=h["history"];start=h["step"]
    elif cp.exists():raise FileExistsError(cp)
    for j in range(start+1,N+1):
        v,w=step(m,opt,x)
        if j%80==0:
            log.append(dict(step=j,completion_loss=v,conditional_width_loss=w))
            save(cp,dict(step=j,contract=cfg,model=m.state_dict(),optimizer=opt.state_dict(),history=log))
    w=a.out/"weights.npz";t=w.with_suffix(".tmp")
    with t.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:v.detach().numpy() for k,v in m.state_dict().items()})
    t.replace(w)
    overall=dict(sources=len(rows),parents=len({q["parent"] for q in rows}),completion_counts=dict(Counter(
        b["completed"] for r in rows for b in r["branches"])),calibrated_on=len(d))
    atom(a.out/"result.json",dict(config=cfg,results={"training":overall,"calibration":pick},history=log,
         calibration_grid=grid,oof=d,missing_fold=unavailable,weights_sha256=sha256(w.read_bytes()).hexdigest(),cpu_seconds=process_time()-c))
    print(json.dumps(dict(rows=overall,gate=pick,grid=grid)))


def audit(a):
    raw=fresh();seal=source_seal([(i,f,r) for i,f,r,_ in raw])
    st,k=public_model(a.weights)
    if (k["seed"],k["held_seal"],k["mode"])!=(a.seed,seal,"single_causal_gate"):raise ValueError("incorrect gate evaluation")
    m=PivotHeads().eval();m.load_state_dict(st);cut=k["gate"]["threshold"]
    _,b,ar,*_=load_stack(a.stack,a.seed);res=defaultdict(Counter);c=process_time();h=[]
    for i,f,x,key in raw:
        pp={};arr=packed(x)
        for mode in ("unit","height_once","ungated_once","gated_once"):
            decision={}
            def choose(e,u,col,s,n,d):
                base=unit_first(e,u)
                if col!=0 or e.sum()<2:return base
                if mode=="unit":z=base
                elif mode=="height_once":z=select_height(e,u,col,s,n,d)
                else:
                    rows,y=candidate_features(e,u,col,s,n,d);z,p=order(m,rows,y)
                    if len(rows)>4 or (mode=="gated_once" and p[z]-p[base]<cut):z=base
                decision.update(base=base,selected=z,eligible=int(e.sum()))
                return z
            t=perf_counter();r=gauss(*arr,b,ar,unit_first,state_select=choose);dt=perf_counter()-t
            v=verify(arr,r);hit=bool(v["ok"] and r["status"]==key)
            z=res[mode];z["n"]+=1;z["exact"]+=int(hit);z["verified"]+=int(v["ok"])
            z["uncertified_complete"]+=int(r["status"] in {"unique","infinite","none"} and not hit)
            changed=decision.get("base")!=decision.get("selected");z["changed"]+=int(changed)
            z["calls"]+=r["calls"];z["seconds"]+=dt
            pp[mode]=dict(status=r["status"],complete=hit,verified=bool(v["ok"]),decision=decision,changed=changed,
                          calls=r["calls"],peak_written_bits=completed_widths(r,arr),seconds=dt)
        for m0,q in pp.items():
            unit=pp["unit"];z=res[m0]
            z["gains_vs_unit"]+=int(q["complete"] and not unit["complete"])
            z["losses_vs_unit"]+=int(unit["complete"] and not q["complete"])
            if q["complete"] and unit["complete"]:
                z["joint"]+=1;z["joint_calls"]+=q["calls"];z["unit_joint_calls"]+=unit["calls"]
        h.append(dict(id=i,family=f,target=key,policies=pp))
        print(json.dumps([i,*[m["status"] for m in pp.values()]]),flush=True)
    atom(a.out,dict(seed=a.seed,seal=seal,threshold=cut,weights_sha=sha256(a.weights.read_bytes()).hexdigest(),
        results=res,details=h,cpu_seconds=process_time()-c))
    print(json.dumps(res))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=("seal","fit","audit"))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--seed",type=int,choices=(37,83),default=37);p.add_argument("--out",type=Path)
    p.add_argument("--shards",type=Path,nargs="+");p.add_argument("--weights",type=Path);p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    if a.kind=="seal":
        q=fresh();print(json.dumps(dict(n=len(q),sha=source_seal([(i,f,r) for i,f,r,_ in q]))))
    elif a.kind=="fit" and a.out and a.shards:fit(a)
    elif a.kind=="audit" and a.out and a.weights:audit(a)
    else:p.error("mode requires its paths")

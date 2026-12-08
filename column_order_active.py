"""Matched enrichment of outcome-aware column ordering using actual labelled branches."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_adaptive_rational_input import load_stack
from audit_learned_scaled_gauss import packed,reference
from column_order_experiment import code as original_code,digest,run_one
from column_order_model import FEATURE_DIM,ColumnOrderRanker,order_features,orders
from learned_arithmetic_chain import save
from pivot_risk_experiment import admitted,source_seal
from portable_optimizer import public_model
from train_value_support_verifier import atom

N=360


def blind():
    out=[]
    for n in (7,8):
        for j,f in enumerate(("chord_band","interlaced_blocks","central_bridge","scaled_spokes","clique_fixed","dep_feedback")):
            s=f"col-enrichment-blind-v1/{n}/{f}";q=Random(int.from_bytes(sha256(s.encode()).digest(),"big"))
            A=[]
            for r in range(n):
                a=[]
                for c in range(n):
                    if j==0:use=abs(r-c)<=1 or (r+c)%7==0
                    elif j==1:use=(r%2==c%2 and abs(r-c)<5) or c==r
                    elif j==2:use=r==n//2 or c==n//2 or abs(r-c)==1 or c==r
                    elif j==3:use=c in (0,n-1) or abs(r-c)<=1
                    elif j==4:use=True
                    else:use=(r+1)%n==c or r==c
                    a.append(Q(q.choice((-5,-3,-1,2,4)),q.choice((2,3,5,7,11))) if use else Q(0))
                a[r]+=Q(1)+sum(map(abs,a))
                A.append(a)
            if j==3:
                for r,a in enumerate(A):
                    c=Q(2**q.randrange(7,12)+q.randrange(1,40),q.choice((13,17,19,23)))
                    A[r]=[x*c for x in a]
            x=[Q(q.randrange(-3,4)) for _ in range(n)]
            p=[tuple(a+[sum(u*v for u,v in zip(a,x,strict=True))]) for a in A]
            if j==5:
                p[-1]=tuple(2*a-b for a,b in zip(p[0],p[1],strict=True))
                if n==8:p[-1]=(*p[-1][:-1],p[-1][-1]+Q(1,7))
            q.shuffle(p);a=tuple(p);order=list(range(n));q.shuffle(order)
            if order==list(range(n)):order=order[2:]+order[:2]
            if not admitted(a,24):raise ValueError("blind input outside comparable bound")
            z=tuple(tuple([r[j] for j in order]+[r[-1]]) for r in a)
            out.extend(((s,f,a),(s+"-cols",f,z)))
    return out


def check_labels(a):
    c=process_time();src=a.screen.read_bytes();raw=json.loads(src)["original_for_learning_only"]
    if len(raw)<6:raise ValueError("too few train-only preview disagreements")
    by=defaultdict(list)
    for u in raw:by[(u["family"],len(u["matrix"]))].append(u)
    spread=[q[j] for j in range(max(map(len,by.values()))) for _,q in sorted(by.items()) if len(q)>j]
    span=spread[a.lo:a.hi]
    if not span or not 0<=a.lo<a.hi:raise ValueError("invalid verified source range")
    _,b,ar,*_=load_stack(a.stack,a.seed);notes=[];r=Counter()
    for p in span:
        d=tuple(tuple(Q(x) for x in y) for y in p["matrix"]);x=packed(d,24);q=orders(*x);key=reference(d);obs=[]
        if set(q)!=set(p["preview"]):raise ValueError("trained allowed orders differ from sealed preview")
        for k,j in q.items():
            z,_=run_one(d,x,j,(b,ar),key);data,mask=order_features(*x,j)
            r["preview_accurate"]+=int(z["exact"]==p["preview"][k] and z["certified"])
            r["verified"]+=int(z["certified"]);r["candidates"]+=1
            obs.append(dict(name=k,features=data.tolist(),mask=mask.tolist(),**z))
        r["parents"]+=1;r["true_disagreements"]+=int(len({o["exact"] for o in obs if o["certified"]})>1)
        notes.append(dict(id=p["id"],family=p["family"],candidates=obs))
        print(json.dumps([p["id"],[z["status"] for z in obs]]),flush=True)
    atom(a.out,dict(screen_sha256=sha256(src).hexdigest(),range=[a.lo,a.hi],seed=a.seed,records=notes,
        results=r,cpu_seconds=process_time()-c))
    print(json.dumps(r))


def pairs(paths,active):
    data={};fingerprint=set();stats=Counter()
    for p in paths:
        z=json.loads(p.read_text())
        if active and "screen_sha256" not in z or not active and z.get("config",{}).get("code")!=original_code():
            raise ValueError("label provenance changed")
        for u in z["records"]:
            if u["id"] in fingerprint:raise ValueError("same train source again")
            fingerprint.add(u["id"]);good=[]
            for a,b in combinations(u["candidates"],2):
                if not a["certified"] or not b["certified"]:continue
                if a["exact"]!=b["exact"]:c=a["exact"];typ="outcome"
                elif not active and a["exact"] and b["exact"]:
                    xa=(a["peak_written_bits"],a["calls"]);xb=(b["peak_written_bits"],b["calls"])
                    if xa==xb:continue
                    c=xa<xb;typ="cost"
                else:continue
                aa,bb=(a,b) if c else (b,a)
                good.append((aa["features"],bb["features"],aa["mask"],bb["mask"]));stats[typ]+=1
            if good:data[u["id"]]=good
    return data,stats


def fit(a):
    c=process_time()
    x,s0=pairs(a.base,False);y,s1=pairs(a.active,True)
    if not x or len(y)<5 or x.keys()&y.keys():raise ValueError("insufficient or overlapping active label parents")
    torch.manual_seed(a.seed);old=ColumnOrderRanker(FEATURE_DIM);new=ColumnOrderRanker(FEATURE_DIM)
    new.load_state_dict(old.state_dict());m=nn.ModuleDict(dict(prior=old,enriched=new));o=torch.optim.AdamW(m.parameters(),lr=.005)
    cfg=dict(seed=a.seed,steps=N,mode="active_column_enrichment",feature_dim=FEATURE_DIM,held=source_seal(blind()),
        code=digest(Path(__file__).name),prior_labels=[digest(z) for z in a.base],active_labels=[digest(z) for z in a.active])
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";start=0;history=[]
    if a.resume:
        q=torch.load(cp,weights_only=True,map_location="cpu")
        if q["contract"]!=cfg or not 0<q["step"]<=N:raise ValueError("resume differs")
        m.load_state_dict(q["model"]);o.load_state_dict(q["optimizer"]);start=q["step"];history=q["history"]
    elif cp.exists():raise FileExistsError(cp)
    def sample(d,r,n=12):
        return [r.choice(d[k]) for k in r.choices(sorted(d),k=n)]
    def loss(model,rows):
        a,b,x,y=(torch.as_tensor(np.asarray(z),dtype=t) for z,t in zip(zip(*rows),(torch.float32,torch.float32,torch.bool,torch.bool),strict=True))
        return F.softplus(model(b,y)-model(a,x)).mean()
    for j in range(start+1,N+1):
        r=Random(a.seed*83527+9679*j);common=sample(x,r)
        base=loss(m["prior"],common+sample(x,r));new0=loss(m["enriched"],common+sample(y,r))
        o.zero_grad(set_to_none=True);(base+new0).backward()
        for v in m.values():torch.nn.utils.clip_grad_norm_(v.parameters(),1.)
        o.step()
        if j%90==0:
            history.append(dict(step=j,prior=float(base.detach()),enriched=float(new0.detach())))
            save(cp,dict(step=j,contract=cfg,model=m.state_dict(),optimizer=o.state_dict(),history=history))
    w=a.out/"weights.npz";t=w.with_suffix(".tmp")
    with t.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:z.detach().numpy() for k,z in m.state_dict().items()})
    t.replace(w)
    r=dict(original_parents=len(x),active_parents=len(y),original_pairs=s0,active_pairs=s1,steps=N,batch_per_arm=24)
    atom(a.out/"result.json",dict(config=cfg,history=history,results={"training":r},weights_sha256=digest(w),cpu_seconds=process_time()-c))
    print(json.dumps(r))


@torch.inference_mode()
def audit(a):
    h=blind();seal=source_seal(h)
    st,cfg=public_model(a.weights)
    if (cfg["seed"],cfg["held"],cfg["mode"],cfg["code"])!=(a.seed,seal,"active_column_enrichment",digest(Path(__file__).name)):
        raise ValueError("different model or holdout")
    models=nn.ModuleDict({"prior":ColumnOrderRanker(FEATURE_DIM),"enriched":ColumnOrderRanker(FEATURE_DIM)}).eval()
    models.load_state_dict(st)
    _,b,ar,*_=load_stack(a.stack,a.seed);tt=process_time();detail=[];rs=defaultdict(Counter);pair=defaultdict(lambda:defaultdict(list))
    for i,(cid,f,r) in enumerate(h):
        x=packed(r,24);o=reference(r);t=perf_counter()
        opts=orders(*x);fs=[order_features(*x,y) for y in opts.values()];labels0=list(opts)
        ft=torch.as_tensor(np.asarray([p[0] for p in fs]),dtype=torch.float32)
        mt=torch.as_tensor(np.asarray([p[1] for p in fs]),dtype=torch.bool)
        prep=perf_counter()-t;target={"given":labels0[0],"degree":"min_degree" if "min_degree" in opts else labels0[0]}
        overhead={}
        for k,m in models.items():
            t=perf_counter();y=m(ft,mt);overhead[k]=perf_counter()-t+prep;target[k]=labels0[int(y.argmax())]
        pp={};modes=list(target);modes=modes[i%4:]+modes[:i%4]
        for k in modes:
            st,_=run_one(r,x,opts[target[k]],(b,ar),o);pp[k]=dict(chosen=target[k],**st)
            q=rs[k];q["n"]+=1;q["exact"]+=int(st["exact"]);q["certified"]+=int(st["certified"])
            q["calls"]+=st["calls"];q["changed"]+=int(target[k]!=labels0[0]);q["seconds"]+=st["wall_seconds"]+overhead.get(k,0.)
            pair[cid.removesuffix("-cols")][k].append(st["exact"])
        for k,pr in pp.items():
            q=rs[k];q["wins_vs_degree"]+=int(pr["exact"] and not pp["degree"]["exact"])
            q["losses_vs_degree"]+=int(pp["degree"]["exact"] and not pr["exact"])
            if all(x["exact"] for x in pp.values()):q["joint_n"]+=1;q["joint_calls"]+=pr["calls"]
        detail.append(dict(id=cid,family=f,reference=o[0],policies=pp));print(json.dumps([cid,*[pp[k]["status"] for k in target]]),flush=True)
    for p in pair.values():
        for k,z in p.items():
            if len(z)!=2:raise ValueError("paired column permutation missing")
            rs[k]["both_orders"]+=int(all(z))
    atom(a.out,dict(seed=a.seed,seal=seal,results=rs,details=detail,weights_sha256=digest(a.weights),cpu_seconds=process_time()-tt))
    print(json.dumps(rs))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("kind",choices=("seal","verify","fit","audit"))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--resume",action="store_true")
    for k in ("screen","weights","out"):p.add_argument("--"+k,type=Path)
    for k in ("lo","hi"):p.add_argument("--"+k,type=int)
    for k in ("base","active"):p.add_argument("--"+k,type=Path,nargs="+")
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    if a.kind=="seal":
        d=blind();print(json.dumps(dict(n=len(d),seal=source_seal(d))))
    elif a.kind=="verify" and a.out and a.screen and a.lo is not None and a.hi is not None:check_labels(a)
    elif a.kind=="fit" and a.out and a.base and a.active:fit(a)
    elif a.kind=="audit" and a.out and a.weights:audit(a)
    else:p.error("mode requires data paths")

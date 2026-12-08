"""Matched outcome models: original branches versus actively enriched train-only data."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random
from time import process_time,perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_adaptive_rational_input import load_stack
from audit_learned_scaled_gauss import packed
from learned_arithmetic_chain import save
from learned_scaled_gauss import gauss
from pivot_risk_certificate import verify
from pivot_risk_data import _rank
from pivot_risk_experiment import admitted,source_seal,unit_first
from pivot_risk_model import FEATURE_DIM,PivotRisk,candidate_features,select_height,select_ranked
from portable_optimizer import public_model
from train_value_support_verifier import atom

STEPN=360
BATCH=32


def sealed_cases():
    """Twelve original parents and paired order permutations, no outcome screening."""
    out=[]
    for n in (4,5,6):
        for f in ("arrow_band","contrast_stride","scaled_hilbert","singular_feedback"):
            key=f"active-enrichment-blind-v1/{f}/{n}"
            r=Random(int.from_bytes(sha256(key.encode()).digest(),"big"))
            sol=[Q(r.choice((-3,-2,-1,1,2,3))) for _ in range(n)]
            a=[[Q(0) for _ in range(n)] for _ in range(n)]
            if f=="arrow_band":
                for i in range(n):
                    a[i][i]=Q(1+r.randint(2,14));a[i][0]+=Q(r.randint(18,97),r.choice((2,3,5)))
                    a[i][(i+1)%n]+=Q(r.randint(-4,8),r.choice((3,5,7)))
                for i in range(1,n,2):
                    top=a[0];a[i]=[x+y*(2**(i+8)+3) for x,y in zip(a[i],top)]
            elif f=="contrast_stride":
                for i in range(n):
                    a[i][i]=Q(17+r.randrange(16));a[i][(i+1)%n]=Q(-r.randint(2,11))
                    a[i][(i-1)%n]=Q(r.choice((-3,2,5)))
                for i in range(1,n):
                    scale=Q(r.choice((-1,1))*(2**r.randrange(8,13)+13),r.choice((2,3,7)))
                    old=a[i-1].copy();new=a[i]
                    a[i]=[x*scale-y for x,y in zip(new,old)]
            elif f=="scaled_hilbert":
                # A small bounded rational Cauchy structure unlike the
                # training generator, with exact known arithmetic.
                for i in range(n):
                    for j in range(n):a[i][j]=Q(r.choice((1,1,2)),i+2*j+8)
            else:
                for i in range(n):
                    a[i][i]=Q(1+r.randrange(10));a[i][(i+1)%n]=-a[i][i]
                # Feedback loop fixes no absolute offset. The dependent
                # extra constraint can be incompatible.
                a[-1]=[x*Q(9,7)-y*Q(5,3) for x,y in zip(a[0],a[1])]
            aug=[tuple(u+[sum(c*z for c,z in zip(u,sol))]) for u in a]
            if f=="singular_feedback" and n==6:aug[-1]=(*aug[-1][:-1],aug[-1][-1]+Q(3,17))
            r.shuffle(aug);a0=tuple(aug);a1=a0[2:]+a0[:2]
            if not admitted(a0,24) or a0==a1:raise ValueError("invalid new independent parent")
            b=_rank(tuple(u[:-1] for u in a0));c=_rank(a0)
            status="none" if c>b else "unique" if b==n else "infinite"
            out.extend(((key,f,a0,status),(key+"/perm",f,a1,status)))
    return out


def pair_rows(paths,active=False):
    d={};n0=0
    for p in paths:
        a=json.loads(p.read_text())
        if active and "screen_sha256" not in a:raise ValueError("active labels missing verified origin")
        if not active and "config" not in a:raise ValueError("original executable labels missing")
        for w in a["records"]:
            if w["id"] in d:raise ValueError("duplicate parent")
            n0+=1
            b=[w["branches"]] if active else [e["branches"] for e in w["frontiers"] if e["col"]==0]
            prs=[]
            for frame in b:
                for u,v in combinations(frame,2):
                    if u["completed"]!=v["completed"]:
                        x,y=(u,v) if u["completed"] else (v,u)
                        prs.append([x["features"],y["features"]])
            if prs:d[w["id"]]=np.asarray(prs,dtype=np.float32)
    return d,n0


def batch(d,r,n):
    keys=sorted(d)
    return np.asarray([d[k][r.randrange(len(d[k]))] for k in (r.choice(keys) for _ in range(n))])


def fit(a):
    c=process_time()
    old,on=pair_rows(a.original);new,an=pair_rows(a.active,active=True)
    if not old or len(new)<6 or old.keys()&new.keys():raise ValueError("insufficient independent active parents")
    torch.manual_seed(a.seed);P=PivotRisk();Q0=PivotRisk();Q0.load_state_dict(P.state_dict())
    m=nn.ModuleDict(dict(original=P,enriched=Q0));opt=torch.optim.AdamW(m.parameters(),lr=.006)
    info=dict(seed=a.seed,steps=STEPN,version=1,mode="matched_active_enrichment",features=FEATURE_DIM,
        code=sha256(Path(__file__).read_bytes()).hexdigest(),old_parents=len(old),active_parents=len(new),
        sealed=source_seal([(i,f,q) for i,f,q,_ in sealed_cases()]),
        source_digests=[sha256(p.read_bytes()).hexdigest() for p in (*a.original,*a.active)])
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";history=[];start=0
    if a.resume:
        z=torch.load(cp,map_location="cpu",weights_only=True)
        if z["contract"]!=info or not 0<z["step"]<=STEPN:raise ValueError("resume identity")
        m.load_state_dict(z["model"]);opt.load_state_dict(z["optimizer"]);start=z["step"];history=z["history"]
    elif cp.exists():raise FileExistsError(cp)
    for j in range(start+1,STEPN+1):
        rr=Random(a.seed*970117+j*3541)
        common=batch(old,rr,BATCH//2);oldonly=batch(old,rr,BATCH//2);active=batch(new,rr,BATCH//2)
        pair0=torch.as_tensor(np.concatenate((common,oldonly),axis=0))
        pair1=torch.as_tensor(np.concatenate((common,active),axis=0))
        q0=m["original"](pair0);q1=m["enriched"](pair1)
        loss0=F.softplus(q0[:,1]-q0[:,0]).mean();loss1=F.softplus(q1[:,1]-q1[:,0]).mean()
        opt.zero_grad(set_to_none=True);(loss0+loss1).backward()
        for v in m.values():torch.nn.utils.clip_grad_norm_(v.parameters(),1)
        opt.step()
        if j%90==0:
            history.append(dict(step=j,loss_original=float(loss0.detach()),loss_enriched=float(loss1.detach())))
            save(cp,dict(step=j,contract=info,model=m.state_dict(),optimizer=opt.state_dict(),history=history))
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(info,sort_keys=True)),**{k:z.detach().numpy() for k,z in m.state_dict().items()})
    tmp.replace(w)
    z=dict(verified_old_sources=on,verified_active_sources=an,completion_pair_old_parents=len(old),
        completion_pair_active_parents=len(new),old_pair_count=sum(map(len,old.values())),
        active_pair_count=sum(map(len,new.values())),updates_per_arm=STEPN,batch_per_arm=BATCH)
    atom(a.out/"result.json",dict(config=info,history=history,results={"training_counts":z},
        weights_sha256=sha256(w.read_bytes()).hexdigest(),cpu_seconds=process_time()-c))
    print(json.dumps(z))


@torch.inference_mode()
def audit(a):
    d=sealed_cases();seal=source_seal([(i,f,v) for i,f,v,_ in d])
    q,k=public_model(a.weights)
    if (k["seed"],k["mode"],k["sealed"],k["code"])!=(a.seed,"matched_active_enrichment",seal,sha256(Path(__file__).read_bytes()).hexdigest()):
        raise ValueError("not the declared trained pair")
    d0=nn.ModuleDict({"original":PivotRisk(),"enriched":PivotRisk()}).eval();d0.load_state_dict(q)
    _,b,ar,*_=load_stack(a.stack,a.seed);c=process_time()
    notes=[];results=defaultdict(Counter);parents=defaultdict(lambda:defaultdict(list))
    for cid,f,rows,key in d:
        x=packed(rows);paired={}
        pref=cid.removesuffix("/perm")
        for mode in ("unit","height","original","enriched"):
            effect={}
            def pick(e,u,col,s,n,d):
                base=unit_first(e,u)
                if col or e.sum()<2:return base
                h=select_height(e,u,col,s,n,d)
                if mode=="unit":z=base
                elif mode=="height" or int(e.sum())>4:z=h
                else:
                    ids,y=candidate_features(e,u,col,s,n,d);z=select_ranked(ids,d0[mode](torch.from_numpy(y)).numpy())
                effect.update(height=h,row=z,eligible=int(e.sum()))
                return z
            t=perf_counter();r=gauss(*x,b,ar,unit_first,state_select=pick);tm=perf_counter()-t
            p=verify(x,r);ok=bool(p["ok"] and r["status"]==key)
            z=results[mode];z["n"]+=1;z["exact"]+=int(ok);z["checked"]+=int(p["ok"])
            z["uncertified"]+=int(r["status"] in ("unique","infinite","none") and not ok)
            z["calls"]+=r["calls"];z["seconds"]+=tm
            paired[mode]=dict(exact=ok,status=r["status"],certified=bool(p["ok"]),calls=r["calls"],decision=effect)
            parents[pref][mode].append(ok)
        for mode,row in paired.items():
            orig=paired["height"];z=results[mode]
            z["rescue_vs_height"]+=int(row["exact"] and not orig["exact"])
            z["loss_vs_height"]+=int(orig["exact"] and not row["exact"])
        notes.append(dict(id=cid,group=f,target=key,policies=paired))
        print(json.dumps([cid,*[x["status"] for x in paired.values()]]),flush=True)
    for source,group in parents.items():
        for k,v in group.items():
            if len(v)!=2:raise ValueError("one of the paired parents is missing")
            results[k]["both_orders"]+=int(all(v))
    atom(a.out,dict(seed=a.seed,seal=seal,results=results,details=notes,
        weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),cpu_seconds=process_time()-c))
    print(json.dumps(results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=("seal","fit","audit"));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--out",type=Path);p.add_argument("--weights",type=Path);p.add_argument("--resume",action="store_true")
    for k in ("original","active"):p.add_argument("--"+k,type=Path,nargs="+")
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    if a.kind=="seal":
        z=sealed_cases();print(json.dumps(dict(n=len(z),seal=source_seal([(i,f,x) for i,f,x,_ in z]))))
    elif a.kind=="fit" and a.out and a.active and a.original:fit(a)
    elif a.kind=="audit" and a.out and a.weights:audit(a)
    else:p.error("require paths")

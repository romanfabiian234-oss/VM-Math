"""Actual arithmetic traces and matched policies for opt-in precision scheduling."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch.nn import functional as F

from audit_adaptive_rational_input import load_stack
from audit_learned_scaled_gauss import packed,unpack
from learned_arithmetic_chain import save
from learned_scaled_gauss import gauss
from pivot_risk_certificate import verify
from pivot_risk_experiment import admitted,source_seal,unit_first
from portable_optimizer import public_model
from train_value_support_verifier import atom
from width_scheduler_data import cases
from width_scheduler_model import BinaryWidthRisk,FEATURE_DIM,conservative_alarm,width_features

LO=24
HI=30
STEPS=360
VALID={"none","unique","infinite"}
CUTS=(.5,.60,.70,.80,.9,.95,.98)
POLICIES=("fixed30","reactive","alarm","learned")


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def code():
    return {k:digest(k) for k in (Path(__file__).name,"width_scheduler_data.py","width_scheduler_model.py",
                    "learned_scaled_gauss.py","pivot_risk_certificate.py")}


def observe(engine,a):
    frame=[]
    skipped=0
    def observer(phase,col,row,width,s,n,d,codes):
        nonlocal skipped
        if width!=LO:return
        if not np.isin(codes,(-3,1)).all():
            skipped+=1;return
        x=width_features(phase,col,row,width,HI,s,n,d)
        y=int((codes==-3).any())
        frame.append(dict(phase=phase,col=col,row=row,x=x.tolist(),overflow=y,
                         over_lanes=int((codes==-3).sum()),alarm=bool(conservative_alarm(phase,col,row,width,HI,s,n,d))))
    z=gauss(*a,*engine,unit_first,promote_to=HI,operation_observer=observer)
    proof=verify(a,z)
    if proof["ok"] is not True or skipped:
        return dict(status=z["status"],eligible=False,diagnostic=proof.get("diagnostic",""),events=[],excluded=skipped)
    return dict(status=z["status"],eligible=True,events=frame,excluded=0,certificate=proof["certificate"])


def collect(a):
    sources=cases("train")
    chosen=sources[a.lo:a.hi]
    if not chosen or not 0<=a.lo<a.hi<=len(sources):raise ValueError("invalid training shard")
    config=dict(seed=a.seed,start=a.lo,end=a.hi,sources=source_seal(sources),code=code(),width=LO,cap=HI)
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"progress.json";records=[]
    if a.resume:
        q=json.loads(cp.read_text())
        if q["config"]!=config:raise ValueError("resume provenance mismatch")
        records=q["records"]
        if [z["id"] for z in records]!=[r[0] for r in chosen[:len(records)]]:raise ValueError("wrong resume subset")
    elif cp.exists():raise FileExistsError(cp)
    _,b,ar,*_=load_stack(a.stack,a.seed);c=process_time();t=perf_counter()
    for i,f,m in chosen[len(records):]:
        if admitted(m,LO):z=observe((b,ar),packed(m,LO))
        else:z=dict(status="input_bound",eligible=False,events=[],excluded=0)
        records.append(dict(id=i,family=f,**z));atom(cp,dict(config=config,records=records))
        print(json.dumps([i,len(z["events"]),sum(v["overflow"] for v in z["events"]),z["status"]]),flush=True)
    n=lambda q:sum(v["overflow"] for v in q["events"])
    summary=dict(n=len(records),eligible=sum(q["eligible"] for q in records),positive_cases=sum(n(q)>0 for q in records),
        positives=sum(map(n,records)),events=sum(len(q["events"]) for q in records),excluded=sum(q["excluded"] for q in records))
    atom(a.out/"result.json",dict(config=config,records=records,summary=summary,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-t))
    print(json.dumps(summary))


def data(shards):
    rows=[];p=set();ident=code();digest0=source_seal(cases("train"))
    for f in shards:
        q=json.loads(f.read_text())
        if q["config"]["code"]!=ident or q["config"]["sources"]!=digest0:raise ValueError("different training provenance")
        for z in q["records"]:
            if z["id"] in p:raise ValueError("duplicate source")
            p.add(z["id"])
            if z["events"] and z["eligible"]:rows.append(z)
    return rows


def family_split(rows):
    # Hash authored source IDs inside families; never split operation events
    # from the same source across fit/calibration.
    by=defaultdict(list)
    for z in rows:by[z["family"]].append(z)
    train=[];dev=[]
    for _,items in sorted(by.items()):
        a=sorted(items,key=lambda x:sha256(("precision-validation-v1:"+x["id"]).encode()).digest())
        n=max(1,len(a)//3) if len(a)>1 else 0
        dev.extend(a[:n]);train.extend(a[n:])
    return train,dev


def calibration(m,d):
    measure=[]
    with torch.inference_mode():
        for c in d:
            events=c["events"]
            x=torch.tensor(np.asarray([p["x"] for p in events],dtype=np.float32))
            vals=m(x).sigmoid().reshape(-1).tolist()
            actual=next((i for i,o in enumerate(events) if o["overflow"]),None)
            measure.append(dict(id=c["id"],logistic=vals,actual=actual,operation_count=len(events)))
    def scores(cut):
        v=Counter(n=len(measure),actual_overflow=sum(row["actual"] is not None for row in measure))
        for row in measure:
            i=next((i for i,v in enumerate(row["logistic"]) if v>=cut),None)
            if i is None:continue
            v["predicted"]+=1
            j=row["actual"]
            if j is None:
                v["false"]+=1
                v["unnecessary_wide_ops"]+=row["operation_count"]-i
            else:
                v["saved"]+=1
                v["matched_operation"]+=int(j==i)
                v["early_steps"]+=j-i
        return dict(cut=cut,counts=dict(v))
    grid=[scores(x) for x in CUTS]
    # Conservative predeclared economic screen. At least two source-level
    # recoveries, at most one false case, early overhead not excessive.
    good=[]
    for o in grid:
        a=Counter(o["counts"])
        if a["saved"]>=2 and a["false"]<=1 and a["unnecessary_wide_ops"]+a["early_steps"]<=a["saved"]*4:
            good.append((a["saved"]-2*a["false"]-.20*a["early_steps"]-.20*a["unnecessary_wide_ops"],o["cut"],o))
    chosen=max(good,key=lambda x:x[:2])[-1] if good else scores(1.01)
    return chosen,grid,measure


def fit(a):
    c=process_time();tiles=data(a.shards);train,dev=family_split(tiles)
    record=[r for q in train for r in q["events"]];nt=sum(r["overflow"] for r in record)
    if not dev or nt<3 or nt==len(record):raise ValueError("insufficient source-disjoint label data")
    x=torch.tensor(np.asarray([r["x"] for r in record],dtype=np.float32))
    y=torch.tensor(np.asarray([r["overflow"] for r in record],dtype=np.float32))
    if x.shape!=(len(record),FEATURE_DIM):raise ValueError("feature schema does not match")
    gain=min(12.,float(((len(record)-nt)/nt)**.5))
    torch.manual_seed(a.seed);m=BinaryWidthRisk(FEATURE_DIM);o=torch.optim.AdamW(m.parameters(),lr=.006)
    cfg=dict(mode="data_calibrated_early_width",seed=a.seed,steps=STEPS,feature_dim=FEATURE_DIM,code=code(),
             train_source_ids=[r["id"] for r in train],dev_source_ids=[r["id"] for r in dev],
             shards=[digest(p) for p in a.shards],held=source_seal(cases("held")))
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";history=[];start=0
    if a.resume:
        h=torch.load(cp,weights_only=True,map_location="cpu")
        if {k:v for k,v in h["contract"].items() if k!="chosen"}!=cfg or not 0<h["step"]<=STEPS:raise ValueError("resume identity")
        m.load_state_dict(h["model"]);o.load_state_dict(h["optimizer"]);start=h["step"];history=h["history"]
    elif cp.exists():raise FileExistsError(cp)
    for j in range(start+1,STEPS+1):
        logit=m(x).reshape(-1)
        loss=F.binary_cross_entropy_with_logits(logit,y,pos_weight=torch.tensor(gain))
        o.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);o.step()
        if j%90==0:
            history.append(dict(step=j,loss=float(loss.detach())))
            save(cp,dict(step=j,contract=cfg,model=m.state_dict(),optimizer=o.state_dict(),history=history))
    m.eval();chosen,grid,rows=calibration(m,dev)
    out=dict(cfg,chosen=chosen)
    save(cp,dict(step=STEPS,contract=out,model=m.state_dict(),optimizer=o.state_dict(),history=history))
    w=a.out/"weights.npz";t=w.with_suffix(".tmp")
    with t.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(out,sort_keys=True)),**{k:z.detach().numpy() for k,z in m.state_dict().items()})
    t.replace(w)
    atom(a.out/"result.json",dict(config=out,history=history,results={"train_events":len(record),"train_positives":nt,
         "train_sources":len(train),"calibration_sources":len(dev),"calibration":chosen},
         threshold_grid=grid,calibration_trace=rows,weights_sha256=digest(w),cpu_seconds=process_time()-c))
    print(json.dumps(dict(train=len(train),validation=len(dev),positives=nt,total=len(record),selection=chosen)))


def outcome(z):
    if z["final"] is None:return None
    return z["status"],z["rank"],z["augmented_rank"],z["free_columns"],z["witness"],unpack(z["final"])


def event_profile(z):
    failed=sum(bool((v[3]==-3).any()) for v in z["arithmetic"])
    return dict(failed_attempts=failed,operations=len(z["arithmetic"]),calls=z["calls"],
        reactive=len(z["promotions"]),early=len(z.get("early_promotions",[])))


@torch.inference_mode()
def audit(a):
    rows=cases("held");seal=source_seal(rows);w,cfg=public_model(a.weights)
    if (cfg["seed"],cfg["code"],cfg["held"])!=(a.seed,code(),seal):raise ValueError("different fitted scheduler")
    model=BinaryWidthRisk(FEATURE_DIM).eval();model.load_state_dict(w)
    cut=cfg["chosen"]["cut"]
    def learned(phase,col,row,wi,cap,s,n,d):
        if cut>1:return False
        x=width_features(phase,col,row,wi,cap,s,n,d)
        return bool(float(model(torch.from_numpy(x[None])).sigmoid().item())>=cut)
    _,b,ar,*_=load_stack(a.stack,a.seed)
    c=process_time();total=defaultdict(Counter);detail=[];parents=defaultdict(lambda:defaultdict(list))
    for i,(key,f,r) in enumerate(rows):
        res={};solutions={}
        if not admitted(r,LO):raise ValueError("held panel requires common 24-bit admission")
        ordered=POLICIES[i%4:]+POLICIES[:i%4]
        for method in ordered:
            bits=HI if method=="fixed30" else LO
            x=packed(r,bits)
            cb={"alarm":conservative_alarm,"learned":learned}.get(method)
            t=perf_counter()
            z=gauss(*x,b,ar,unit_first,promote_to=HI,precision_select=cb);dt=perf_counter()-t
            v=verify(x,z);ok=bool(v["ok"] and z["status"] in VALID)
            solutions[method]=outcome(z)
            record=dict(status=z["status"],certified=bool(v["ok"]),complete=ok,seconds=dt,profile=event_profile(z),
                diagnostic=v.get("diagnostic"),early=z.get("early_promotions",[]),reactive=z["promotions"])
            res[method]=record
            pref=key.removesuffix("/perm");parents[pref][method].append(ok)
        allsame=all(v["complete"] for v in res.values()) and all(v==solutions["reactive"] for v in solutions.values())
        for method,z in res.items():
            q=total[method]
            q["n"]+=1;q["complete"]+=int(z["complete"]);q["certified"]+=int(z["certified"])
            q["uncertified_completion"]+=int(z["status"] in VALID and not z["complete"])
            q["new_loss_vs_reactive"]+=int(res["reactive"]["complete"] and not z["complete"])
            q["trajectory_output_diff_vs_reactive"]+=int(solutions[method]!=solutions["reactive"])
            q["seconds"]+=z["seconds"];q.update(z["profile"])
            if allsame:
                q["joint_n"]+=1;q["joint_seconds"]+=z["seconds"];q["joint_calls"]+=z["profile"]["calls"]
        detail.append(dict(id=key,family=f,policies=res));print(json.dumps([key,*[res[n]["status"] for n in POLICIES]]),flush=True)
    for i,pair in parents.items():
        for n,v in pair.items():
            total[n]["exact_all_orders"]+=int(all(v))
    atom(a.out,dict(seed=a.seed,seal=seal,threshold=cut,weights_sha256=digest(a.weights),
        results=total,details=detail,cpu_seconds=process_time()-c))
    print(json.dumps(total))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=("seal","collect","fit","audit"))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path);p.add_argument("--weights",type=Path)
    p.add_argument("--lo",type=int);p.add_argument("--hi",type=int)
    p.add_argument("--shards",type=Path,nargs="+");p.add_argument("--resume",action="store_true")
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    if a.kind=="seal":
        q={sp:cases(sp) for sp in ("train","held")}
        ca=lambda x:tuple(sorted(x))
        if {ca(z) for i,f,z in q["train"]}&{ca(z) for i,f,z in q["held"]}:raise ValueError("data overlap")
        print(json.dumps({sp:dict(seal=source_seal(a0),n=len(a0),families=Counter(f for i,f,z in a0)) for sp,a0 in q.items()}))
    elif a.kind=="collect" and a.out and a.lo is not None and a.hi is not None:collect(a)
    elif a.kind=="fit" and a.out and a.shards:fit(a)
    elif a.kind=="audit" and a.out and a.weights:audit(a)
    else:p.error("mode inputs required")

"""Paired execution of global and local widening on new synthetic or independent systems."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter,process_time

import numpy as np
import torch

from audit_adaptive_rational_input import load_stack
from audit_learned_scaled_gauss import packed,reference,unpack
from learned_gauss_width_shadow import gauss_shadow
from learned_scaled_gauss import gauss
from pivot_risk_certificate import verify
from pivot_risk_experiment import admitted,source_seal,unit_first
from portable_optimizer import public_model
from train_value_support_verifier import atom
from width_scheduler_experiment import LO,HI,code,event_profile,outcome
from width_scheduler_model import BinaryWidthRisk,FEATURE_DIM,width_features
from width_shadow_certificate import verify_shadow

MODES=("fixed30","global_retry","global_early","shadow_retry","shadow_early")


def independent(p):
    raw=p.read_bytes();d=json.loads(raw);out=[]
    if len(d)!=10 or len({x["id"] for x in d})!=10:raise ValueError("ten independent systems required")
    for x in d:
        m=tuple(tuple(Q(t) for t in r) for r in x["matrix"])
        key=reference(m)
        if x["status"]!=key[0] or key[0]=="unique" and tuple(r[-1] for r in key[-1])!=tuple(Q(y) for y in x["answer"]):
            raise ValueError("independent mathematical key differs")
        if not admitted(m,LO):raise ValueError("independent input over scope")
        out.append((x["id"],"independent_original",m))
    return out,sha256(raw).hexdigest()


def stress():
    """Fresh structured cases; deliberately cover transient vs persistent growth."""
    res=[]
    for n in (4,5,6):
        for sub in (0,1):
            for f in ("local_only","persistent","too_wide","easy"):
                a=[[Q(0)]*(n+1) for i in range(n)]
                if f=="local_only":
                    k,m,old=2**12+sub,2**12+1+3*sub,2**24-(2+n+sub)
                elif f=="persistent":
                    k,m,old=2**12+sub,2**12+1+3*sub,0
                elif f=="too_wide":
                    k,m,old=2**16+sub,2**16+1+3*sub,2**24-(2+n+sub)
                else:k,m,old=7+n,11+sub,3
                # chosen solution x=1, y=0, remaining x_j=j-1
                a[0][:2]=Q(1),Q(k);a[0][-1]=Q(1)
                a[1][:2]=Q(m),Q(old);a[1][-1]=Q(m)
                for j in range(2,n):
                    a[j][j]=Q(1);a[j][-1]=Q(j-1)
                    # A coupled chain leaves additional post-overflow work.
                    # Keep it sparse and benign enough for a 24-bit result.
                    if j>=3:a[j][j-1]=Q(-1);a[j][-1]=Q(1)
                if sub:a=a[1:]+a[:1]
                q=tuple(map(tuple,a))
                if not admitted(q,LO):raise ValueError("outside declared synthetic width")
                res.append((f"shadow-v1/{n}/{f}/{sub}",f,q))
    return res


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    d,ext=independent(a.fixture) if a.fixture else (stress(),None)
    m=BinaryWidthRisk(FEATURE_DIM).eval();z,k=public_model(a.weights)
    if (k["code"],k["seed"])!=(code(),a.seed):raise ValueError("not the declared frozen scheduler")
    m.load_state_dict(z);cut=k["chosen"]["cut"]
    def learned(phase,col,row,w,cap,s,n,d):
        return cut<=1 and bool(float(m(torch.from_numpy(width_features(phase,col,row,w,cap,s,n,d)[None])).sigmoid().item())>=cut)
    _,b,ar,*_=load_stack(a.stack,a.seed);c=process_time()
    def comp(args,mode):
        if mode.startswith("shadow"):
            return gauss_shadow(*args,b,ar,unit_first,cap=HI,precision_select=learned if mode.endswith("early") else None)
        return gauss(*args,b,ar,unit_first,promote_to=HI,precision_select=learned if mode.endswith("early") else None)
    _,_,warm=stress()[-1]
    for j in MODES:comp(packed(warm,HI if j=="fixed30" else LO),j)
    results=defaultdict(Counter);by=defaultdict(lambda:defaultdict(Counter));notes=[]
    for i,(cid,g,rows) in enumerate(d):
        x=packed(rows,LO);wide=packed(rows,HI)
        trace={};outs={};timing=defaultdict(list)
        for rep in range(a.repeats):
            for v in range(len(MODES)):
                mode=MODES[(v+i+2*rep)%len(MODES)];args=wide if mode=="fixed30" else x
                t=perf_counter();u=comp(args,mode);timing[mode].append(perf_counter()-t)
                if not rep:
                    trace[mode]=u;outs[mode]=outcome(u)
                elif (u["status"],outcome(u),event_profile(u))!=(trace[mode]["status"],outs[mode],event_profile(trace[mode])):
                    raise ValueError("non-reproducible execution across timing repeats")
        case={}
        for mode,u in trace.items():
            if mode.startswith("shadow"):k=verify_shadow(x,u,HI)
            else:k=verify(wide if mode=="fixed30" else x,u)
            solved=bool(k["ok"] and u["status"] in ("unique","none","infinite"))
            prof=event_profile(u)
            prof["retained_shadow_writes"]=sum(e["status"]=="ok" and e["store_width"]==LO for e in u.get("shadow_events",[]))
            prof["wide_attempts"]=sum(w==HI for w in u.get("arithmetic_widths",[]))
            if not mode.startswith("shadow"):
                # The published global journal labels the first width
                # change exactly; its failed narrow attempt remains narrow.
                p=u.get("promotions",[]);e=u.get("early_promotions",[])
                marker=tuple((p or e)[0][:3]) if p or e else None
                started=(mode=="fixed30");wcount=0;skipped=0
                for entry in u["arithmetic"]:
                    if not started and marker==tuple(entry[:3]):
                        if e or skipped:started=True
                        else:skipped+=1
                    wcount+=int(started)
                prof["wide_attempts"]=wcount
            for h in (results[mode],by[g][mode]):
                h["n"]+=1;h["solved"]+=int(solved);h["certified"]+=int(k["ok"]);h["total_median_seconds"]+=median(timing[mode])
                h["lost_vs_global"]+=int(outs["global_retry"] is not None and not solved)
                h["math_diff_vs_global"]+=int(outs[mode]!=outs["global_retry"]);h.update(prof)
            case[mode]=dict(status=u["status"],certificate=k,profile=prof,final_stored_width=u["width"],
                actual_attempt_widths=u.get("arithmetic_widths"),shadow_events=u.get("shadow_events",[]),seconds=timing[mode])
        notes.append(dict(id=cid,family=g,policies=case))
        print(json.dumps([cid,*[case[k]["status"] for k in MODES]]),flush=True)
    atom(a.out,dict(seed=a.seed,seal=source_seal(d),fixture_sha=ext,repeats=a.repeats,weights_sha=digest(a.weights),
        threshold=cut,results=results,by_family=by,details=notes,cpu_seconds=process_time()-c))
    print(json.dumps(results))


def digest(p):return sha256(p.read_bytes()).hexdigest()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83),required=True);p.add_argument("--threads",type=int,default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--repeats",type=int,choices=(1,2,3),default=2)
    for x in ("fixture","weights","out"):p.add_argument("--"+x,type=Path,required=x!="fixture")
    run(p.parse_args())

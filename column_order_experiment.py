"""Train an opt-in one-shot neural column planner without online branch execution."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch.nn import functional as F

from audit_adaptive_rational_input import load_stack
from audit_learned_scaled_gauss import packed,reference,unpack
from column_order_model import ColumnOrderRanker,FEATURE_DIM,order_features,orders
from learned_arithmetic_chain import save
from learned_gauss_width_shadow import gauss_receipt
from pivot_risk_certificate import verify
from pivot_risk_experiment import admitted,completed_widths,source_seal,unit_first
from portable_optimizer import public_model
from train_value_support_verifier import atom
from width8_order_held import cases as held
from width_scheduler_data import cases as coach

N=420


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def code():
    return {f:digest(f) for f in (Path(__file__).name,"column_order_model.py","width8_order_held.py","width_scheduler_data.py")}


def train():
    data=coach("train")
    # One member of each generated family/shape plus a matched second
    # parent from the historically difficult groups. Fixed before fitting.
    return [v for v in data if v[0].endswith("/0") or
            v[1] in {"near_cancel","wide_product","coprime_columns"}]


def invert(q,N0):
    v=[None]*N0
    for i,x in enumerate(q):v[x]=i
    if any(x is None for x in v):raise ValueError("not bijective")
    return tuple(v)


def permute_x(args,p):
    # Runtime permutation, pure address selection no arithmetic.
    cols=(*p,len(p))
    if tuple(sorted(p))!=tuple(range(len(p))):raise ValueError("bad learned permutation")
    return tuple(q[:,cols,...].copy() for q in args)


def cert(r,x,perm,z,oracle):
    v=verify(x,z,max_size=8)
    exact=bool(v["ok"] and z["status"]==oracle[0])
    restored=None
    if exact and z["status"]!="none":
        mat=unpack(z["final"])
        q=[Q(0)]*len(r)
        for k,c in enumerate(z["pivot_columns"]):q[c]=mat[k][-1]
        inv=invert(perm,len(r));restored=[q[i] for i in inv]
        exact=all(sum(a*b for a,b in zip(t[:-1],restored,strict=True))==t[-1] for t in r)
        if z["status"]=="unique":exact=exact and restored==[x[-1] for x in oracle[-1]]
    return dict(exact=exact,certified=bool(v["ok"]),diagnostic=v.get("diagnostic"),
                permutation=list(perm),status=z["status"],calls=int(z["calls"]),
                peak_written_bits=completed_widths(z,x),promoted=bool(z["promotions"]),
                original_order_solution=[str(x) for x in restored] if exact and restored is not None else None)


def run_one(r,x,perm,core,oracle):
    a=permute_x(x,perm)
    t=perf_counter();z=gauss_receipt(*a,*core,unit_first,max_size=8,cap=30);wall=perf_counter()-t
    p=cert(r,a,perm,z,oracle)
    return dict(**p,wall_seconds=wall),z


def labels(a):
    xs=train();d=xs[a.lo:a.hi]
    if not d or not 0<=a.lo<a.hi<=len(xs):raise ValueError("invalid train-only shard")
    cfg=dict(seed=a.seed,code=code(),train_seal=source_seal(xs),start=a.lo,end=a.hi)
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"progress.json";records=[]
    if a.resume:
        z=json.loads(cp.read_text())
        if z["config"]!=cfg:raise ValueError("incompatible label resumption")
        records=z["records"]
        if [t["id"] for t in records]!=[q[0] for q in d[:len(records)]]:raise ValueError("resume offset differs")
    elif cp.exists():raise FileExistsError(cp)
    _,b,ar,*_=load_stack(a.stack,a.seed);c=process_time()
    for cid,f,r in d[len(records):]:
        if not admitted(r,24):raise ValueError("label source outside width")
        x=packed(r,24);cl=orders(*x);o=reference(r);pp=[]
        for k,perm in cl.items():
            st,z=run_one(r,x,perm,(b,ar),o)
            feat,mask=order_features(*x,perm)
            pp.append(dict(name=k,features=feat.tolist(),mask=mask.tolist(),**st))
        records.append(dict(id=cid,family=f,reference=o[0],candidates=pp))
        atom(cp,dict(config=cfg,records=records))
        print(json.dumps([cid,len(pp),[z["status"] for z in pp]]),flush=True)
    totals=Counter()
    for r in records:
        c0=r["candidates"]
        totals["sources"]+=1;totals["candidates"]+=len(c0)
        totals["certified"]+=sum(q["certified"] for q in c0)
        totals["completion_disagreements"]+=int(len({q["exact"] for q in c0 if q["certified"]})>1)
        totals["different_width_successes"]+=int(len({q["peak_written_bits"] for q in c0 if q["exact"]})>1)
    atom(a.out/"result.json",dict(config=cfg,records=records,summary=totals,cpu_seconds=process_time()-c))
    print(json.dumps(totals))


def facts(shards):
    lists=[];ids=set();summary=Counter();a=code();ds=source_seal(train())
    for p in shards:
        raw=json.loads(p.read_text());cfg=raw["config"]
        if cfg["code"]!=a or cfg["train_seal"]!=ds:raise ValueError("label producer changed")
        for record in raw["records"]:
            if record["id"] in ids:raise ValueError("overlapping train shards")
            ids.add(record["id"]);pairs=[]
            for q,z in combinations(record["candidates"],2):
                if not q["certified"] or not z["certified"]:continue
                if q["exact"]!=z["exact"]:greater=q["exact"];layer="solved"
                elif q["exact"]:
                    x=(q["peak_written_bits"],q["calls"]);y=(z["peak_written_bits"],z["calls"])
                    if x==y:continue
                    greater=x<y;layer="width_or_calls"
                else:continue
                u,v=(q,z) if greater else (z,q)
                pairs.append((u["features"],v["features"],u["mask"],v["mask"]))
                summary[layer]+=1
            if pairs:lists.append((record["id"],pairs))
    if len(lists)<4:raise ValueError("too few informative source parents")
    return lists,summary


def fit(a):
    from random import Random
    c=process_time();d,groups=facts(a.shards)
    torch.manual_seed(a.seed);m=ColumnOrderRanker(FEATURE_DIM);o=torch.optim.AdamW(m.parameters(),lr=.005)
    cfg=dict(mode="outcome_column_rank",seed=a.seed,steps=N,feature_dim=FEATURE_DIM,code=code(),
         sources=[i for i,_ in d],train_artifacts=[digest(p) for p in a.shards],held=source_seal(held()))
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";history=[];start=0
    if a.resume:
        z=torch.load(cp,weights_only=True,map_location="cpu")
        if z["contract"]!=cfg or not 0<z["step"]<=N:raise ValueError("resume provenance")
        m.load_state_dict(z["model"]);o.load_state_dict(z["optimizer"]);start=z["step"];history=z["history"]
    elif cp.exists():raise FileExistsError(cp)
    for j in range(start+1,N+1):
        s=Random(a.seed*1503641+j*3791)
        sample=[s.choice(s.choice(d)[1]) for _ in range(24)]
        x,y,mx,my=(torch.as_tensor(np.asarray(t),dtype=typ) for t,typ in zip(zip(*sample),
                  (torch.float32,torch.float32,torch.bool,torch.bool),strict=True))
        p,q=m(x,mx),m(y,my)
        loss=F.softplus(q-p).mean();o.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
        if j%105==0:
            history.append(dict(step=j,loss=float(loss.detach()),fit_batch_correct=int((p>q).sum())))
            save(cp,dict(step=j,model=m.state_dict(),optimizer=o.state_dict(),contract=cfg,history=history))
    p=a.out/"weights.npz";t=p.with_suffix(".tmp")
    with t.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:v.detach().numpy() for k,v in m.state_dict().items()})
    t.replace(p)
    atom(a.out/"result.json",dict(config=cfg,history=history,results={"rank_pairs":dict(groups),"parents":len(d)},
          weights_sha256=digest(p),cpu_seconds=process_time()-c))
    print(json.dumps(dict(groups=groups,parents=len(d))))


@torch.inference_mode()
def audit(a):
    rows=held();seal=source_seal(rows);w,k=public_model(a.weights)
    if (k["held"],k["seed"],k["mode"],k["code"])!=(seal,a.seed,"outcome_column_rank",code()):raise ValueError("wrong held or model")
    m=ColumnOrderRanker(FEATURE_DIM).eval();m.load_state_dict(w)
    _,b,ar,*_=load_stack(a.stack,a.seed)
    c=process_time();stats=defaultdict(Counter);out=[];matched=defaultdict(lambda:defaultdict(list))
    for i,(cid,f,r) in enumerate(rows):
        if not admitted(r,24):raise ValueError("held input width not comparable")
        x=packed(r,24);o=reference(r)
        start=perf_counter()
        choices=orders(*x);names=list(choices)
        pairs=[order_features(*x,p) for p in choices.values()]
        t=torch.tensor(np.asarray([z[0] for z in pairs]),dtype=torch.float32)
        masks=torch.tensor(np.asarray([z[1] for z in pairs]),dtype=torch.bool)
        ps=m(t,masks);model_time=perf_counter()-start
        learned=names[int(ps.argmax())]
        targets={"as_given":names[0],"min_degree":"min_degree" if "min_degree" in choices else names[0],"learned":learned}
        rr={}
        order=list(targets);order=order[i%3:]+order[:i%3]
        for mode in order:
            pick=targets[mode];st,z=run_one(r,x,choices[pick],(b,ar),o)
            if mode=="learned":st["candidate_score_seconds"]=model_time
            rr[mode]=dict(chosen=pick,**st)
            q=stats[mode]
            q["n"]+=1;q["exact"]+=int(st["exact"]);q["certified"]+=int(st["certified"]);q["calls"]+=st["calls"]
            q["seconds"]+=st["wall_seconds"]+(model_time if mode=="learned" else 0)
            q["changed"]+=int(pick!=names[0]);q["bound_refusals"]+=int(st["status"]=="overflow")
            q["uncertified_completion"]+=int(st["status"] in ("unique","none","infinite") and not st["exact"])
            matched[cid.removesuffix("-cols")][mode].append(st["exact"])
        if all(z["exact"] for z in rr.values()):
            for k0,z in rr.items():stats[k0]["joint_solved"]+=1;stats[k0]["joint_calls"]+=z["calls"]
        out.append(dict(id=cid,family=f,math=o[0],policies=rr));print(json.dumps([cid,learned,*[rr[z]["status"] for z in targets]]),flush=True)
    for q in matched.values():
        for i,b0 in q.items():
            if len(b0)!=2:raise ValueError("missing paired source record")
            stats[i]["both_orders"]+=int(all(b0))
    atom(a.out,dict(seed=a.seed,seal=seal,results=stats,details=out,weights_sha256=digest(a.weights),cpu_seconds=process_time()-c))
    print(json.dumps(stats))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=("seal","labels","fit","audit"));p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--threads",type=int,default=1);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path);p.add_argument("--weights",type=Path);p.add_argument("--resume",action="store_true")
    p.add_argument("--lo",type=int);p.add_argument("--hi",type=int);p.add_argument("--shards",type=Path,nargs="+")
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    if a.kind=="seal":print(json.dumps({k:dict(n=len(z),seal=source_seal(z)) for k,z in (("train",train()),("held",held()))}))
    elif a.kind=="labels" and a.out and a.lo is not None and a.hi is not None:labels(a)
    elif a.kind=="fit" and a.out and a.shards:fit(a)
    elif a.kind=="audit" and a.out and a.weights:audit(a)
    else:p.error("required paths unavailable")

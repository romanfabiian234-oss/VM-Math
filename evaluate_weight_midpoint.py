"""Compare one predeclared same-lineage checkpoint midpoint with both endpoints."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from audit_aggregate_width import panel
from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import evaluate, goal_pairs
from audit_neural_plan_execution import arithmetic
from audit_question_sensitivity import source
from learned_division_selector import Ranker
from learned_gsm_baseline import read
from neural_paired_metrics import paired_changes


def weight_midpoint(base,continuation,out):
    a_hash=sha256(base.read_bytes()).hexdigest()
    z_hash=sha256(continuation.read_bytes()).hexdigest()
    with np.load(base,allow_pickle=False) as a,np.load(continuation,allow_pickle=False) as b:
        initial,final=(json.loads(str(x["metadata"])) for x in (a,b))
        if final.get("trajectory")!="predicted" or final.get("trajectory_base_sha256")!=a_hash or (
               final["seed"]!=initial["seed"] or a["vocab"].tolist()!=b["vocab"].tolist() or a.files!=b.files):
            # Existing exporters may change archive order, never change its keys.
            if not(final.get("trajectory")=="predicted" and final.get("trajectory_base_sha256")==a_hash
                   and final["seed"]==initial["seed"] and a["vocab"].tolist()==b["vocab"].tolist()
                   and set(a.files)==set(b.files)):
                raise ValueError("models do not share one verified trajectory")
        d={}
        disp=mass=0.
        for key in sorted(set(a.files)-{"metadata","vocab"}):
            x,y=a[key],b[key]
            if x.shape!=y.shape or x.dtype!=y.dtype or x.dtype.kind!="f" or not(np.isfinite(x).all()and np.isfinite(y).all()):
                raise ValueError("invalid interpolation tensor")
            dx=y.astype(np.float64)-x
            disp+=float((dx*dx).sum())
            mass+=float((x.astype(np.float64)**2).sum())
            d[key]=(x.astype(np.float64)+.5*dx).astype(x.dtype)
        cfg={**initial,"midpoint_initial":a_hash,"midpoint_final":z_hash,"midpoint_fraction":.5}
        with out.open("xb") as f:
            np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),vocab=a["vocab"],**d)
    return dict(**cfg,relative_update_l2=(disp/mass)**.5,weight_sha256=sha256(out.read_bytes()).hexdigest())


def run(a):
    torch.set_num_threads(a.threads)
    t=perf_counter()
    a.out.mkdir(parents=True,exist_ok=True)
    models=[]
    weights={}
    for seed,b,f in zip((37,83),a.base,a.continuation,strict=True):
        mid=a.out/f"midpoint-{seed}.npz"
        r=weight_midpoint(b,f,mid)
        if r["seed"]!=seed:
            raise ValueError("misidentified model")
        weights[seed]={"base":b,"continued":f,"midpoint":mid}
        models.append(r)
    core=arithmetic(a.arithmetic)
    division=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        cfg=json.loads(str(z["metadata"]))
        if cfg["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("arithmetic pin not satisfied")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    agg,_,seal=panel(a.aggregate,a.gsm,a.svamp,a.asdiv)
    svamp=[dict(question=r["Body"]+" "+r["Question"],answer=f'#### {r["Answer"]}') for r in source(a.svamp)]
    asdiv,_=verified_rows(a.asdiv,a.gsm)
    all_rows={"aggregate":agg,"gsm":read(a.gsm,"test"),"svamp":svamp,"asdiv":asdiv,"goals":goal_pairs()}
    data={}
    for key,p in all_rows.items():
        cache={}
        data[key]={}
        for seed,paths in weights.items():
            outcomes,scores={},{}
            for tag,w in paths.items():
                v=evaluate(w,p,core,division,pairs=key=="goals",with_indices=True,offline=False,
                           batch_size=80,arith_cache=cache)
                outcomes[tag]=set(v.pop("verified_indices")["neural"])
                scores[tag]=v["counters"]["neural"]
            data[key][str(seed)]=dict(rows=len(p),counts=scores,
                                     midpoint_vs_base=paired_changes(outcomes["base"],outcomes["midpoint"]),
                                     midpoint_vs_continued=paired_changes(outcomes["continued"],outcomes["midpoint"]))
    return dict(configuration=models,aggregate_seal=seal,results=data,wall_seconds=perf_counter()-t)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("gsm","svamp","asdiv","aggregate","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--base",type=Path,nargs=2,required=True)
    p.add_argument("--continuation",type=Path,nargs=2,required=True)
    p.add_argument("--threads",type=int,choices=(1,2,3),default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2))

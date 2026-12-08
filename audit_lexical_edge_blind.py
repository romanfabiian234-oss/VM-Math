"""Evaluate the separately authored fixed lexical-target panel with sealed labels."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from audit_aggregate_width import Deny
from audit_blind_arithmetic import previous
from audit_constant_planner_external import evaluate,load_checkpoint
from audit_lexical_edge_adapters import factory,structural
from audit_neural_plan_execution import arithmetic
from audit_quantity_role import load
from audit_rationale_blind import data_for
from audit_relation_pairs import both
from learned_division_selector import Ranker


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    t,c=perf_counter(),process_time()
    deny=Deny(previous(a.gsm,a.svamp,a.asdiv,a.aggregate,a.prior_pairs))
    old,_=load(Path("data/role-grounding-pairs.json"),Deny(()))
    for r in old:
        from audit_aggregate_width import key
        deny.add(key(r["question"]))
    n=6
    rows,_=load(a.panel,deny,pin=a.panel_sha,pairs=2*n)
    classes={"exact":[r for r in rows if r["id"].startswith("edge-x-")],
             "paraphrase":[r for r in rows if r["id"].startswith("edge-p-")]}
    if any(len(rs)!=2*n for rs in classes.values()):raise ValueError("sealed category size")
    profiles=[Counter(tuple(r["label"]) for r in p) for p in classes.values()]
    if profiles[0]!=profiles[1] or not all(len(r["label"])==1 and len(r["visible"])==4 for r in rows):
        raise ValueError("unmatched operation or input strata")
    net,v,conf=load_checkpoint(a.base)
    earlier=json.loads(a.broad.read_text())
    if earlier["seed"]!=conf["seed"] or earlier["arms"]["baseline"]["weights_sha256"]!=sha256(a.base.read_bytes()).hexdigest():
        raise ValueError("unmatched broad evaluation")
    core=arithmetic(a.arithmetic);rank=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong division checkpoint")
        rank.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    out={}
    caches={k:{} for k in classes}
    for arm in ("baseline","aligned","rotated"):
        w=a.base if arm=="baseline" else getattr(a,arm)
        if earlier["arms"][arm]["weights_sha256"]!=sha256(w.read_bytes()).hexdigest():raise ValueError("changed scored weight")
        fn=(lambda x,p,m,n,_:net(x,p,m,n)) if arm=="baseline" else factory(net,w,a.base,arm,earlier["fit_sha256"])[0]
        got={}
        for k,r in classes.items():
            z=evaluate(a.base,r,core,rank,loaded=(net,v,conf),offline=False,with_indices=True,
                       batch_predict=fn,arith_cache=caches[k])
            hits=set(z["verified_indices"]["neural"])
            got[k]=dict(first=structural(data_for(v,r),[q["question"] for q in r],fn,paired=True),
                        scores=z["counters"]["neural"],full_answer_pairs=both(hits,len(r)))
        out[arm]=got
    def pair(arm,key):return out[arm][key]["first"]["first_pairs"]
    b=earlier["arms"]
    ext={k:b["aligned"]["scores"][k]["counts"].get("correct",0)-b["baseline"]["scores"][k]["counts"].get("correct",0)
         for k in ("gsm","svamp","asdiv")}
    gate=(pair("aligned","exact")-pair("rotated","exact")>=2 and
          pair("aligned","exact")>=pair("baseline","exact") and
          pair("aligned","paraphrase")>=pair("baseline","paraphrase") and
          all(ext[k]>=m for k,m in (("gsm",-2),("svamp",-3),("asdiv",-5))))
    return dict(seed=conf["seed"],panel_sha256=a.panel_sha,panels={k:len(v) for k,v in classes.items()},
                compared_exact_fingerprints=len(deny.exact),arms=out,gains_vs_base=ext,pass_seed_gate=gate,
                wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","svamp","asdiv","aggregate","base","rotated","aligned","broad","panel"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--prior-pairs",type=Path,nargs="+",required=True)
    p.add_argument("--panel-sha",required=True)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--threads",type=int,default=2)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))

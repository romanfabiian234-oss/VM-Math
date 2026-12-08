"""Evaluate lexical edge heads, rotated controls and unchanged bases with neural inference."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from audit_aggregate_width import Deny,panel as aggregate_panel
from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import evaluate,load_checkpoint
from audit_neural_plan_execution import arithmetic
from audit_quantity_role import load as role_panel
from audit_question_sensitivity import source
from audit_rationale_blind import data_for
from audit_relation_pairs import both,load as operation_panel
from audit_stop_attribution import first_departure
from learned_division_selector import Ranker
from learned_gsm_baseline import read
from neural_first_branch import pack
from train_constant_planner import batch,prepare
from train_lexical_quantity_edges import EdgeAdapter,edges
from learned_trace_planner import LIMIT


def factory(net,w,base,arm,fit_sha):
    with np.load(w,allow_pickle=False) as z:
        conf=json.loads(str(z["metadata"]))
        value=z["weight"].copy()
    if (value.shape!=(2,2) or value.dtype!=np.float32 or not np.isfinite(value).all() or
            conf["arm"]!=arm or conf["steps"]!=350 or conf["fit_sha256"]!=fit_sha or
            conf["base_sha256"]!=sha256(base.read_bytes()).hexdigest()):
        raise ValueError("adapter not matched to base or fit")
    adapter=EdgeAdapter(net).eval()
    with torch.no_grad():adapter.proj.weight.copy_(torch.from_numpy(value))
    def predict(x,p,m,steps,questions):
        return adapter(x,p,m,steps,torch.from_numpy(np.stack([edges(q,arm) for q in questions])))
    return predict,conf


def structural(rows,questions,predict,*,paired=False):
    first=set();whole=set();reason=Counter()
    for start in range(0,len(rows),64):
        sample=rows[start:start+64]
        x,p,m,*_=batch([(t,s,[]) for t,s,_ in sample],np.arange(len(sample)))
        tr=pack(*predict(x,p,m,LIMIT,questions[start:start+64]))
        for j,(g,(_,_,r)) in enumerate(zip(tr,sample,strict=True),start=start):
            depth,why=first_departure(g,r)
            if depth>0:first.add(j)
            if why=="exact_stop":whole.add(j)
            reason[why]+=1
    return dict(first=len(first),whole=len(whole),first_pairs=both(first,len(rows)) if paired else None,
                by_departure=reason)


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    wall,cpu=perf_counter(),process_time()
    net,v,base=load_checkpoint(a.base)
    vocab,_,structure,idx=prepare(a.gsm,include_source_ids=True)
    if v!=vocab:raise ValueError("wrong baseline vocab")
    fit_sha=sha256(json.dumps(idx["enhanced"]["train"],separators=(",",":")).encode()).hexdigest()
    core=arithmetic(a.arithmetic);rank=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong arithmetic weights")
        rank.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    role,_=role_panel(Path("data/role-grounding-pairs.json"),Deny(()))
    op=operation_panel(Path("data/neurally_sealed_relations.json"),Deny(()))
    asdiv,asf=verified_rows(a.asdiv,a.gsm)
    agg,agf,ag=aggregate_panel(a.aggregate,a.gsm,a.svamp,a.asdiv)
    svamp=[dict(question=r["Body"]+" "+r["Question"],answer=f'#### {r["Answer"]}') for r in source(a.svamp)]
    panels=dict(gsm=read(a.gsm,"test"),svamp=svamp,asdiv=asdiv,aggregate=agg,role=role,operation=op)
    caches={k:{} for k in panels}
    held=structure["enhanced"]["held"]
    natural=read(a.gsm,"train")
    held_q=[natural[i]["question"] for i in idx["enhanced"]["held"]]
    rec={}
    prev=None
    for arm in ("baseline","rotated","aligned"):
        if arm=="baseline":
            fn=lambda x,p,m,s,_: net(x,p,m,s)
            weights=a.base
        else:
            weights=getattr(a,arm)
            fn,c=factory(net,weights,a.base,arm,fit_sha)
            signature={k:v for k,v in c.items() if k!="arm"}
            if c["seed"]!=base["seed"] or (prev is not None and prev!=signature):raise ValueError("unmatched adapter fits")
            prev=signature
        rr={}
        for k,r in panels.items():
            measured=evaluate(a.base,r,core,rank,loaded=(net,v,base),offline=False,
                              with_indices=True,arith_cache=caches[k],batch_size=64,batch_predict=fn)
            vals=set(measured["verified_indices"]["neural"])
            rr[k]=dict(rows=len(r),counts=measured["counters"]["neural"],verified_indices=sorted(vals))
            if k in ("role","operation"):
                rr[k].update(structural(data_for(v,r),[i["question"] for i in r],fn,paired=True),answer_pairs=both(vals,len(r)))
        rec[arm]=dict(weights_sha256=sha256(weights.read_bytes()).hexdigest(),scores=rr,held=structural(held,held_q,fn))
    return dict(seed=base["seed"],arms=rec,fit_sha256=fit_sha,asdiv_scope=asf,aggregate_sha256=ag,
                aggregate_scope=agf,wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","svamp","asdiv","aggregate","base","rotated","aligned"):
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--threads",type=int,default=2)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))

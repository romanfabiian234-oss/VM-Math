"""Measure answers, genuine held programs, and opt-in observer accuracy separately."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import resource
from random import Random
from time import perf_counter,process_time

import numpy as np
import torch
from torch.nn import functional as F

from audit_aggregate_width import panel as aggregate_panel
from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import evaluate,load_checkpoint,goal_pairs
from audit_latent_value_targets import used_register_values
from audit_neural_plan_execution import arithmetic
from audit_operand_lexical_grounding import pairs_for
from audit_question_sensitivity import source
from audit_typed_quantities import internal
from learned_division_selector import Ranker
from learned_gsm_baseline import read
from learned_rationale_observer import preceding_good
from learned_quantity_supervision import prefix_mask
from learned_trace_planner import LIMIT
from neural_paired_metrics import paired_changes
from train_constant_planner import batch,prepare


def make_holdout(gsm,vocab,constant,raw_ids):
    lookup={w:i for i,w in enumerate(vocab)}
    raw=read(gsm,"train")
    out=[]
    for k,source_id in enumerate(raw_ids):
        for row in pairs_for(raw[source_id],constant):
            a=[lookup[w] for w in row["candidate_positive"] if w in lookup]
            b=[lookup[w] for w in row["candidate_decoy"] if w in lookup]
            if a and b and not set(a).intersection(b):
                out.append((k,row["exact_step"]-1,a,b))
    return out


@torch.no_grad()
def observer(net,bank,authentic,cases):
    facts=[]
    rng=Random(491337)
    for i in range(0,len(cases),48):
        part=cases[i:i+48]
        examples=[authentic[j] for j,_,_,_ in part]
        x,p,m,o,l,r=batch(examples,np.arange(len(examples)))
        pred=net(x,p,m,LIMIT,with_action_states=True)
        # No action budget is inferred from the verified target.
        p0,p1,p2=(v[:,:o.shape[1]] for v in pred[:3])
        extra=p1.shape[-1]-l.shape[-1]
        valid=preceding_good((p0,p1,p2),(o,F.pad(l,(0,extra)),F.pad(r,(0,extra))))
        step=torch.tensor([k for _,k,_,_ in part])
        n=torch.arange(len(part))
        eligible=valid[n,step]
        asked=pred[-1][n,step]
        options=[];order=[]
        for _,_,aa,bb in part:
            a,b=bank[aa].mean(0),bank[bb].mean(0)
            swap=rng.randrange(2)
            options.append(torch.stack((b,a) if swap else (a,b)))
            order.append(swap)
        equ=net.rationale_head(asked,torch.stack(options)).argmax(-1)==torch.tensor(order)
        facts.extend(zip(eligible.tolist(),equ.tolist(),strict=True))
    return facts


def value_holdout(gsm,constant,raw_ids,prepared):
    raw=read(gsm,"train")
    return [(i,j,u,v,k-1) for i,(source,case) in enumerate(zip(raw_ids,prepared,strict=True))
            for j,u,v,k,_ in used_register_values(raw[source],case,constant)]


@torch.no_grad()
def value_observer(net,authentic,cases):
    facts=[]
    for i in range(0,len(cases),48):
        part=cases[i:i+48]
        data=[authentic[x] for x,*_ in part]
        f,p,m,o,l,r=batch(data,np.arange(len(data)))
        pred=net(f,p,m,LIMIT,with_unit_states=True)
        a,b,c=(u[:,:o.shape[1]] for u in pred[:3])
        extra=b.shape[-1]-l.shape[-1]
        good=prefix_mask((a,b,c),o,F.pad(l,(0,extra)),F.pad(r,(0,extra)))
        j=torch.tensor([a[1] for a in part])
        k=torch.arange(len(part))
        pred_val=net.value_head(pred[-1][1][k,j])
        target=torch.tensor([a[2:] for a in part])
        yes=torch.stack([y.argmax(-1) for y in pred_val],1).eq(target).all(1)
        facts.extend(zip(good[k,j].tolist(),yes.tolist(),strict=True))
    return facts


def run(a):
    torch.set_num_threads(a.threads)
    start,cpu=perf_counter(),process_time()
    core=arithmetic(a.arithmetic)
    division=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong arithmetic bundle")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    asdiv,ac=verified_rows(a.asdiv,a.gsm)
    svamp=[dict(question=x["Body"]+" "+x["Question"],answer=f'#### {x["Answer"]}') for x in source(a.svamp)]
    aggregate,ac2,agg_pin=aggregate_panel(a.aggregate,a.gsm,a.svamp,a.asdiv)
    external=dict(gsm=read(a.gsm,"test"),svamp=svamp,asdiv=asdiv,aggregate=aggregate,goal_pairs=goal_pairs())
    v,c,p,ids=prepare(a.gsm,include_source_ids=True)
    auth=p["enhanced"]["held"]
    cases=(value_holdout(a.gsm,c,ids["enhanced"]["held"],auth) if a.value_mode
           else make_holdout(a.gsm,v,c,ids["enhanced"]["held"]))
    baseline_hash=None;bank=None;seed=None
    results={}
    targeted={}
    refs={}
    cache={k:{} for k in external}
    for model_path in a.weights:
        obj=load_checkpoint(model_path)
        net,vocab,cfg=obj
        mode=cfg.get("latent_value_observer" if a.value_mode else "authentic_rationale_observer","baseline")
        if vocab!=v or seed not in (None,cfg["seed"]) or mode in results:
            raise ValueError("incompatible comparison contract")
        seed=cfg["seed"]
        digest=sha256(model_path.read_bytes()).hexdigest()
        if mode=="baseline":
            baseline_hash=digest
            bank=net.emb.weight.detach().clone()
        elif baseline_hash is None or cfg["initial_sha256"]!=baseline_hash:
            raise ValueError("compare only matched original base first")
        out=dict(config=cfg,weights_sha256=digest,external={},structural=internal(net,auth))
        for k,rows0 in external.items():
            e=evaluate(model_path,rows0,core,division,offline=False,with_indices=True,
                       batch_size=80,arith_cache=cache[k],loaded=obj,pairs=k=="goal_pairs")
            got=set(e["verified_indices"]["neural"])
            if mode=="baseline":
                refs[k]=got
            out["external"][k]=dict(rows=len(rows0),counts=e["counters"]["neural"],paired_vs_base=paired_changes(refs[k],got))
        if mode!="baseline":
            actual=value_observer(net,auth,cases) if a.value_mode else observer(net,bank,auth,cases)
            targeted[mode]=actual
            out["observer_own_mask"]=dict(candidate_positions=len(actual),eligible=sum(x for x,_ in actual),
                                           right=sum(x and y for x,y in actual))
        results[mode]=out
    if set(targeted)!={"linked","detached"}:
        raise ValueError("need both intervention arms")
    d,l=targeted["detached"],targeted["linked"]
    inter=dict(candidates=len(cases),eligible=0,detached_right=0,linked_right=0)
    for (ad,cd),(al,cl) in zip(d,l,strict=True):
        if ad and al:
            inter["eligible"]+=1
            inter["detached_right"]+=int(cd)
            inter["linked_right"]+=int(cl)
    return dict(seed=seed,models=results,matched_observer_mask=inter,asdiv_filters=ac,aggregate_filters=ac2,
                aggregate_sha256=agg_pin,
                wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","svamp","asdiv","aggregate"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("weights",type=Path,nargs=3)
    p.add_argument("--value-mode",action="store_true")
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2,sort_keys=True))

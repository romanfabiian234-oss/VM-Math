"""Compare answer and either-reference plan accuracy on fixed unseen rows."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch

from audit_aggregate_width import panel as aggregate_panel
from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import evaluate,load_checkpoint,goal_pairs
from audit_neural_plan_execution import arithmetic
from audit_question_sensitivity import source
from audit_typed_quantities import score_plan
from learned_division_selector import Ranker
from learned_gsm_baseline import read
from learned_plan_reordering import alternative
from learned_trace_planner import LIMIT
from neural_paired_metrics import paired_changes
from train_constant_planner import batch,prepare


@torch.no_grad()
def score_schedule(net,rows):
    exact=[0,0,0]
    reorder=[0,0,0,0]
    for i in range(0,len(rows),64):
        data=rows[i:i+64]
        q,p,m,o,l,r=batch(data,np.arange(len(data)))
        z=net(q,p,m,LIMIT)
        alt=[alternative(x[-1]) for x in data]
        changed=[(t,h,list(s)) if s is not None else (t,h,g)
                 for (t,h,g),s in zip(data,alt,strict=True)]
        _,_,_,a,b,c=batch(changed,np.arange(len(data)))
        x,_,f=score_plan(z,(o,l,r))
        y,_,_=score_plan(z,(a,b,c))
        e=x|y
        select=torch.tensor([s is not None for s in alt])
        exact[0]+=int(x.sum());exact[1]+=int(e.sum());exact[2]+=int(f.sum())
        reorder[0]+=int(select.sum())
        reorder[1]+=int((x&select).sum())
        reorder[2]+=int((e&select).sum())
        reorder[3]+=int((y&~x&select).sum())
    return dict(rows=len(rows),canonical_plan=exact[0],either_verified_plan=exact[1],canonical_first_op=exact[2],
                reorderable_rows=reorder[0],reorderable_canonical_plan=reorder[1],
                reorderable_either_verified_plan=reorder[2],reorderable_alternative_only=reorder[3])


def run(a):
    torch.set_num_threads(a.threads)
    start,cpu=perf_counter(),process_time()
    core=arithmetic(a.arithmetic)
    div=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong arithmetic checkpoint")
        div.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    asdiv,asfilters=verified_rows(a.asdiv,a.gsm)
    svamp=[dict(question=x["Body"]+" "+x["Question"],answer=f'#### {x["Answer"]}') for x in source(a.svamp)]
    ag,agfilters,pin=aggregate_panel(a.aggregate,a.gsm,a.svamp,a.asdiv)
    panels=dict(gsm=read(a.gsm,"test"),svamp=svamp,asdiv=asdiv,aggregate=ag,goal_pairs=goal_pairs())
    v,c,d=prepare(a.gsm)
    held=d["enhanced"]["held"]
    base=None;seed=None;out={};refs={}
    cache={k:{} for k in panels}
    for model_path in a.weights:
        obj=load_checkpoint(model_path)
        net,vocab,config=obj
        mode=config.get("proof_schedule","baseline")
        if vocab!=v or seed not in (None,config["seed"]) or mode in out:
            raise ValueError("comparison model mismatch")
        seed=config["seed"]
        digest=sha256(model_path.read_bytes()).hexdigest()
        if mode=="baseline":
            base=digest
        elif base is None or config["initial_sha256"]!=base:
            raise ValueError("base model differs")
        score=dict(config=config,weights_sha256=digest,held_programs=score_schedule(net,held),external={})
        for k,r in panels.items():
            e=evaluate(model_path,r,core,div,offline=False,with_indices=True,batch_size=80,
                       arith_cache=cache[k],loaded=obj,pairs=k=="goal_pairs")
            p=set(e["verified_indices"]["neural"])
            if mode=="baseline":
                refs[k]=p
            score["external"][k]=dict(rows=len(r),counters=e["counters"]["neural"],paired_vs_baseline=paired_changes(refs[k],p))
        out[mode]=score
    if set(out)!={"baseline","single","marginal"}:
        raise ValueError("incomplete schedule controls")
    return dict(seed=seed,models=out,asdiv_filters=asfilters,aggregate_filters=agfilters,
                aggregate_sha256=pin,wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","svamp","asdiv","aggregate"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("weights",nargs=3,type=Path)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2,sort_keys=True))

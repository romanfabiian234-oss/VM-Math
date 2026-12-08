"""Score matched typed-quantity models on sealed text; labels never enter forward."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch
from torch.nn import functional as F

from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import evaluate,load_checkpoint,goal_pairs
from audit_neural_plan_execution import arithmetic
from audit_question_sensitivity import source
from batched_neural_math import replay_all
from experiments.typed_quantities.generate import SPLITS
from learned_division_selector import Ranker
from learned_gsm_baseline import read
from learned_quantity_supervision import prefix_mask
from learned_trace_planner import LIMIT
from neural_paired_metrics import paired_changes
from neural_trace_corpus import mentions
from train_constant_planner import CORE,batch,prepare
from typed_quantity_corpus import as_tensors,compile_pairs,get_records


def score_plan(pred,reference):
    o,l,r=reference
    u,v,w=(x[:,:o.shape[1]] for x in pred)
    extra=v.shape[-1]-l.shape[-1]
    if extra<0:
        raise ValueError("invalid predicted pointer width")
    hit=prefix_mask((u,v,w),o,F.pad(l,(0,extra)),F.pad(r,(0,extra)))
    n=(o>=0).sum(-1)-1
    pos=torch.arange(len(n))
    final=hit[pos,n-1]&(u[pos,n].argmax(-1)==4)
    return final,hit,(u[:,0].argmax(-1)==o[:,0])


def paired(bits):
    if len(bits)%2:
        raise ValueError("missing twin")
    return sum(x and y for x,y in zip(bits[::2],bits[1::2],strict=True))


def both_by_domain(bits,rows):
    panels={}
    for i,row in enumerate(rows[::2]):
        panels.setdefault(str(row["domain"]),[]).append(bits[2*i] and bits[2*i+1])
    return {k:{"both":sum(v),"pairs":len(v)} for k,v in panels.items()}


def plan_batches(net,ds,observer):
    for i in range(0,len(ds),64):
        rows=ds[i:i+64]
        x,p,m,o,l,r=batch(rows,np.arange(len(rows)))
        out=net(x,p,m,LIMIT,with_unit_states=observer)
        exact,prefix,first=score_plan(out[:3],(o,l,r))
        yield i,exact,prefix,first,out


@torch.no_grad()
def synthetic(net,vocab,contract,groups,core,division,caches):
    res={}
    for split,records in groups.items():
        data=compile_pairs(records,vocab)
        rows=[r for pair in records for r in pair["variants"]]
        concrete=[tuple(n for _,n in mentions(x["text"],words=True)) for x in rows]
        target=[Fraction(x["answer"]) for x in rows]
        constants=[Fraction(x) for x in contract["constants"]]
        plans=[];first_actions=[];correct_answer=[];nn=Counter();units=Counter()
        for i,exact,prefix,first,out in plan_batches(net,[r for r,_ in data],True):
            plans.extend(exact.tolist())
            first_actions.extend(first.tolist())
            a,k=out[-1]
            x,y,z,w=as_tensors([obs for _,obs in data[i:i+len(exact)]],prefix.shape[1])
            for term,state,di,ro,valid in (("input",a,x,y,y>=0),
                                        ("intermediate",k[:,:prefix.shape[1]],z,w,(w>=0)&prefix)):
                if bool(valid.any()):
                    dlog,rlog=net.unit_head(state[valid])
                    units[term+"_n"]+=int(valid.sum())
                    units[term+"_dimension_exact"]+=int((dlog.argmax(-1)==di[valid]).all(-1).sum())
                    units[term+"_role_exact"]+=int((rlog.argmax(-1)==ro[valid]).sum())
            actions=[[tuple(x) for x in zip(*member,strict=True)]
                     for member in zip(*(x.argmax(-1).tolist() for x in out[:3]),strict=True)]
            actual=replay_all(actions,concrete[i:i+len(exact)],constants,CORE,core,division,cache=caches[split])
            good=[tag=="finished" and value==truth for (tag,value),truth in zip(actual,target[i:i+len(exact)],strict=True)]
            nn.update(tag for tag,_ in actual)
            correct_answer.extend(good)
        res[split]=dict(rows=len(rows),pairs=len(rows)//2,programs=sum(plans),both_programs=paired(plans),
                        first_actions=sum(first_actions),both_first_actions=paired(first_actions),
                        correct_answers=sum(correct_answer),both_answers=paired(correct_answer),
                        neural_status=nn,both_programs_by_domain=both_by_domain(plans,rows),unit_observer=units)
    return res


@torch.no_grad()
def internal(net,rows):
    exact=first=0
    for i,x,_,f,_ in plan_batches(net,rows,False):
        exact+=int(x.sum())
        first+=int(f.sum())
    return dict(rows=len(rows),exact_program=exact,first_operation=first)


def run(a):
    torch.set_num_threads(a.threads)
    start,cpu=perf_counter(),process_time()
    core=arithmetic(a.arithmetic)
    division=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong arithmetic pair")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    dev={}
    pins={}
    for section in SPLITS:
        if section!="train":
            dev[section],pins[section]=get_records(a.data,section)
    asdiv,filters=verified_rows(a.asdiv,a.gsm)
    svamp=[{"question":x["Body"]+" "+x["Question"],"answer":f'#### {x["Answer"]}'} for x in source(a.svamp)]
    external=dict(gsm=read(a.gsm,"test"),svamp=svamp,asdiv=asdiv,goal_pairs=goal_pairs())
    v0,_,pack=prepare(a.gsm)
    auth=pack["enhanced"]["held"]
    out={}
    for_replay={k:{} for k in dev}
    benchmark_cache={k:{} for k in external}
    references={}
    seed=None
    for path in a.weights:
        obj=load_checkpoint(path)
        net,vocab,config=obj
        if vocab[:len(v0)]!=v0 or seed not in (None,config["seed"]):
            raise ValueError("vocabulary/seed mismatch")
        seed=config["seed"]
        mode=config.get("typed_surface_arm",config.get("typed_quantity_supervision","baseline"))
        if mode in out:
            raise ValueError("duplicate arm")
        d=dict(weights_sha256=sha256(path.read_bytes()).hexdigest(),config=config,external={},
               authentic_structure=internal(net,auth))
        for name,rows in external.items():
            z=evaluate(path,rows,core,division,offline=False,with_indices=True,
                       arith_cache=benchmark_cache[name],batch_size=80,loaded=obj,pairs=name=="goal_pairs")
            index=set(z["verified_indices"]["neural"])
            if mode=="baseline":
                references[name]=index
            if name not in references:
                raise ValueError("put the original baseline first")
            d["external"][name]=dict(counters=z["counters"]["neural"],rows=len(rows),
                                     paired_to_original=paired_changes(references[name],index))
        if mode!="baseline":
            d["sealed"]=synthetic(net,vocab,config,dev,core,division,for_replay)
        out[mode]=d
    possible={"baseline","detached","linked"} if not a.surface else {"baseline","detached","surface-v1"}
    if set(out)!=possible:
        raise ValueError("missing comparison arm")
    if {out[k]["config"]["typed_initial_sha256"] for k in possible-{"baseline"}}!={out["baseline"]["weights_sha256"]}:
        raise ValueError("unequal warm start")
    return dict(panels=pins,models=out,seed=seed,asdiv_filters=filters,
                wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("data","gsm","svamp","asdiv"):
        p.add_argument("--"+arg,required=True,type=Path)
    p.add_argument("weights",nargs=3,type=Path)
    p.add_argument("--surface",action="store_true")
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),sort_keys=True,indent=2))

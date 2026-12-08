"""How many suffix errors occur while the real neural numeric path is still live?"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from audit_neural_plan_execution import arithmetic
from audit_stop_attribution import first_departure
from batched_neural_math import step_all
from learned_division_selector import Ranker
from learned_gsm_baseline import read
from learned_trace_planner import LIMIT
from neural_first_branch import pack
from neural_trace_corpus import mentions
from train_constant_planner import CORE,MENTIONS,batch,prepare


def active_numeric_steps(model,division,action,visible,constants):
    tables=[{**dict(enumerate(z)),**{MENTIONS+i:v for i,v in enumerate(constants)}} for z in visible]
    alive=set(range(len(action)))
    rows=[{"live":set(),"decision":{},"value":None} for _ in action]
    cache={}
    for depth in range(LIMIT):
        work=[];where=[]
        for i in sorted(alive):
            row,slots=rows[i],tables[i]
            row["live"].add(depth)
            op,l,r=action[i][depth]
            if op==4:
                row["decision"][depth]="stop"
                alive.remove(i);continue
            if l not in slots or r not in slots:
                row["decision"][depth]="missing_value"
                alive.remove(i);continue
            work.append((op,slots[l],slots[r]));where.append(i)
        new=list(dict.fromkeys(k for k in work if k not in cache))
        if new:cache.update(zip(new,step_all(model,division,new),strict=True))
        for i,c in zip(where,work,strict=True):
            v=cache[c]
            if v is None:
                rows[i]["decision"][depth]="unsupported"
                alive.remove(i);continue
            tables[i][CORE+depth]=v;rows[i]["value"]=v
            rows[i]["decision"][depth]="computed"
        if not alive:break
    return rows


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    t,cpu=perf_counter(),process_time()
    voc,cons,data,ids=prepare(a.gsm,include_source_ids=True)
    d={"held":data["enhanced"]["held"]};q=read(a.gsm,"train")
    seen={"held":[[x[1] for x in mentions(q[i]["question"],words=True)] for i in ids["enhanced"]["held"]]}
    source=a.blind.read_bytes();known=json.loads(source)
    if len(known)!=59:raise ValueError("narrow independent panel differs")
    # Existing independent cases provide operator labels and answers, but not
    # slots. Keep them for outcome/availability only, not causal suffix labels.
    val=arithmetic(a.arithmetic);div=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong division companion")
        div.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    final={}
    for p in a.weights:
        net,v,conf=load_checkpoint(p)
        if v!=voc:raise ValueError("encoding differs")
        samples=d["held"]
        counted=Counter();stats=Counter()
        for offset in range(0,len(samples),64):
            block=samples[offset:offset+64]
            t0,loc,m,*_=batch([(k,l,[]) for k,l,_ in block],np.arange(len(block)))
            plan=pack(*net(t0,loc,m,LIMIT))
            scope=active_numeric_steps(val,div,plan,seen["held"][offset:offset+64],cons)
            for route,result,(_,_,gold) in zip(plan,scope,block,strict=True):
                idx,why=first_departure(route,gold)
                counted["rows"]+=1
                counted["first_exact"]+=idx>0
                for depth,tag in result["decision"].items():
                    stats[f"depth{depth}_{tag}"]+=1
                if len(gold)>=2 and 0<idx<len(gold):
                    counted["later_error_after_correct_start"]+=1
                    counted["later_"+why]+=1
                    if idx in result["live"] and all(result["decision"].get(i)=="computed" for i in range(idx)):
                        counted["later_error_live_previous_numbers"]+=1
                        counted["live_"+why]+=1
                        if why in {"wrong_operands","wrong_operator"}:
                            counted["later_action_error_live_numbers"]+=1
                        op,l,r=route[idx]
                        if why in {"wrong_operands","wrong_operator"} and (l>=CORE or r>=CORE):
                            counted["live_error_reused_predicted_register"]+=1
        final[str(conf["seed"])]=dict(path_sha256=sha256(p.read_bytes()).hexdigest(),near_bounds=counted,typed_path_states=stats,
                                    candidate_signal=counted["later_action_error_live_numbers"]>=60)
    return dict(results=final,blind_panel_sha256=sha256(source).hexdigest(),
                scope="Frozen free rollout; prior register numbers generated by learned arithmetic and never supplied to planner. No attribution of error cause or training.",
                wall_seconds=perf_counter()-t,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("gsm","blind"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("weights",type=Path,nargs=2)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))

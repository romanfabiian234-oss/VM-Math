"""Find model-correctable GSM8K train problems, with matched non-mined controls."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from audit_neural_first_branch import integer_fraction
from audit_neural_plan_execution import arithmetic
from batched_neural_math import replay_all
from learned_division_selector import Ranker
from learned_gsm_baseline import read
from neural_first_branch import CORE,encode_examples,same_reference
from step_branch_proposals import propose_at_steps
from train_constant_planner import prepare


def run(a):
    torch.set_num_threads(a.threads)
    start=time.perf_counter()
    base,v,_=load_checkpoint(a.weights)
    words,constants,panels,ids=prepare(a.data,include_source_ids=True)
    if v!=words:
        raise ValueError("changed vocabulary")
    seed=json.loads(read_meta(a.weights))["seed"]
    source=read(a.data,"train")
    split=ids["enhanced"]["train"]
    rows=panels["enhanced"]["train"]
    subset=np.random.default_rng(81336).permutation(len(split))[:1600].tolist()
    requests=[source[split[i]] for i in subset]
    references=[rows[i][2] for i in subset]
    prepared,_=encode_examples(requests,v)
    division=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("arithmetic mismatch")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    core=arithmetic(a.arithmetic)
    selected=[]
    controls=[]
    proof=Counter()
    cache={}
    for j in range(0,len(prepared),32):
        batch=prepared[j:j+32]
        ids_local=[r[0] for r in batch]
        gold=[integer_fraction(requests[r]["answer"]) for r in ids_local]
        problem=[r[2] for r in batch]
        g,_,alternatives=propose_at_steps(base,[r[1] for r in batch])
        def ok(data):
            actual=replay_all(data,problem,constants,CORE,core,division,cache=cache)
            return [status=="finished" and value==answer for (status,value),answer in zip(actual,gold,strict=True)]
        gr=ok(g)
        ar={k:(rows,enabled,ok(rows)) for k,(rows,_,_,enabled) in alternatives.items()}
        for l,i in enumerate(ids_local):
            ref=references[i]
            if gr[l] or same_reference(g[l],ref):
                continue
            found=[k for k,(progs,enabled,answers) in ar.items()
                   if enabled[l] and answers[l] and same_reference(progs[l],ref)]
            item=(split[subset[i]],len(ref),ref[0][0],bool(ref[0][0]==g[l][0][0]))
            if found:
                selected.append(item)
                proof[f"step_{found[0]}"]+=1
            else:
                controls.append(item)
    rng=np.random.default_rng(94892)
    rng.shuffle(controls)
    train_mined=[]
    train_control=[]
    for s,length,op,first in selected:
        match=next((j for j,(_,l,o,f) in enumerate(controls) if (l,o,f)==(length,op,first)),None)
        if match is None:
            proof["dropped_without_exact_match"]+=1
            continue
        t,*_=controls.pop(match)
        train_mined.append(s)
        train_control.append(t)
    if len(set(train_mined+train_control))!=2*len(train_mined):
        raise ValueError("overlapping selections")
    if not set(train_mined+train_control)<=set(split) or set(train_mined+train_control)&set(ids["enhanced"]["held"]):
        raise ValueError("training rows cross the holdout boundary")
    return dict(seed=seed,baseline_sha256=sha256(a.weights.read_bytes()).hexdigest(),verified_mined=len(selected),
                used=len(train_mined),mined_ids=train_mined,control_ids=train_control,selection_stats=proof,
                input_seed=81336,match_seed=94892,elapsed_seconds=time.perf_counter()-start)


def read_meta(path):
    with np.load(path,allow_pickle=False) as d:
        return str(d["metadata"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("--threads",type=int,choices=(1,2,3),default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2))

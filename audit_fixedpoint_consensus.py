"""Evaluate independent model agreement for answers previously declined."""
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

from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import load_checkpoint
from audit_fixedpoint_predicted_plans import CHECKS,lookup_rows
from audit_neural_plan_execution import arithmetic
from audit_question_sensitivity import source
from batched_neural_math import replay_all
from learned_division_selector import Ranker
from learned_fixedpoint_chain import replay_decimal
from learned_gsm_baseline import read
from learned_trace_planner import LIMIT,MENTIONS
from train_constant_planner import CORE,batch


def plan_signature(actions,mentions,constants):
    """Compare evidence identity and expression topology, never its value."""
    memory={i:(("text",i),frozenset()) for i in range(mentions)}
    memory.update({MENTIONS+j:(("constant",j),frozenset()) for j in range(constants)})
    last=None
    for i,(op,a,b) in enumerate(actions):
        if op==4:
            # Reject dead steps and preserve subtraction/division orientation.
            return last[0] if last is not None and len(last[1])==i else None
        if not 0<=op<4 or a not in memory or b not in memory:
            return None
        x,left=memory[a]
        y,right=memory[b]
        if op in (0,2) and repr(y)<repr(x):
            x,y=y,x
        last=((op,x,y),left|right|{i})
        memory[CORE+i]=last
    return None


@torch.no_grad()
def infer(net,rows):
    if not rows:
        return []
    complete=[]
    for i in range(0,len(rows),64):
        examples=rows[i:i+64]
        x,p,m,*_=batch([e[1] for e in examples],np.arange(len(examples)))
        choices=[z.argmax(-1).tolist() for z in net(x,p,m,LIMIT)]
        complete.extend(tuple(zip(*x,strict=True)) for x in zip(*choices,strict=True))
    return complete


def same_answer(one,two):
    return one[0]==two[0]=="finished" and one[1]==two[1]


def add_scores(out,offer,refs):
    out.update(offered=len(offer),correct=sum(refs[i][4] is not None and Fraction(v)==refs[i][4] for i,v in offer))
    out["wrong_or_unverifiable"]=out["offered"]-out["correct"]


def score(rows,net,other,vocab,constants,core,division):
    data,skipped=lookup_rows(rows,vocab)
    base_cache={};decimal_cache={}
    t=perf_counter()
    action=infer(net,data)
    t_primary=perf_counter()-t
    old=replay_all(action,[d[3] for d in data],list(map(Fraction,constants)),CORE,core,division,cache=base_cache)
    proposed=replay_decimal(action,[d[2] for d in data],CORE,core,division,constants=constants,cache=decimal_cache)
    changed=[i for i,(a,b) in enumerate(zip(old,proposed,strict=True)) if a[0]!="finished" and b[0]=="finished"]
    c=[data[i] for i in changed]
    t=perf_counter()
    new_action=infer(other,c)
    second=replay_decimal(new_action,[r[2] for r in c],CORE,core,division,constants=constants,cache=decimal_cache) if c else []
    t_check=perf_counter()-t
    policies={x:{} for x in ("ungated_extension","answer_vote","exact_plan_vote")}
    add_scores(policies["ungated_extension"],[(i,proposed[i][1]) for i in changed],data)
    same=[];exact=[]
    for i,(pos,ans) in zip(changed,zip(new_action,second,strict=True),strict=True):
        if not same_answer(proposed[i],ans):
            continue
        same.append((i,ans[1]))
        first=plan_signature(action[i],len(data[i][2]),len(constants))
        other_sig=plan_signature(pos,len(data[i][2]),len(constants))
        if first is not None and first==other_sig:
            exact.append((i,ans[1]))
    add_scores(policies["answer_vote"],same,data)
    add_scores(policies["exact_plan_vote"],exact,data)
    return dict(rows=len(rows),skipped=skipped,second_model_cases=len(changed),old_status=Counter(x for x,_ in old),
                old_correct=sum(state=="finished" and v==d[4] for (state,v),d in zip(old,data,strict=True)),
                additional=policies,primary_planner_seconds=t_primary,secondary_planner_and_replay_seconds=t_check)


def run(a):
    torch.set_num_threads(a.threads)
    start,cpu=perf_counter(),process_time()
    n0,v0,c0=load_checkpoint(a.seed37)
    n1,v1,c1=load_checkpoint(a.seed83)
    if v0!=v1 or c0["constants"]!=c1["constants"] or (c0["seed"],c1["seed"])!=(37,83) or any(
            c.get("paired_replay")!="fixed-grad" or c.get("step_reading") or c.get("lexical_mode") for c in (c0,c1)):
        raise ValueError("expected the matched fixed-domain planners")
    core=arithmetic(a.arithmetic)
    r=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("mismatched arithmetic weights")
        r.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    svamp=[dict(question=x["Body"]+" "+x["Question"],answer=f'#### {x["Answer"]}') for x in source(a.svamp)]
    asdiv,filter_counts=verified_rows(a.asdiv,a.gsm)
    external=dict(gsm=read(a.gsm,"test"),svamp=svamp,asdiv=asdiv)
    result={}
    for seed,primary,secondary in ((37,n0,n1),(83,n1,n0)):
        scored={name:score(data,primary,secondary,v0,c0["constants"],core,r) for name,data in external.items()}
        if {k:z["old_correct"] for k,z in scored.items()}!=CHECKS[seed]:
            raise ValueError("baseline parity failed")
        result[str(seed)]=scored
    return dict(results=result,asdiv_filters=filter_counts,criteria="Only newly proposed outputs, retain the baseline exactly.",
                wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("seed37","seed83","gsm","svamp","asdiv"):
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),sort_keys=True,indent=2))

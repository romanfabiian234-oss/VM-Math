"""Frozen tests on compositional phrasing, numeric shifts and ordinary tasks."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
import resource
from time import perf_counter,process_time

import numpy as np
import torch

from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import evaluate,goal_pairs,load_checkpoint
from audit_neural_plan_execution import arithmetic
from batched_neural_math import replay_all
from audit_question_sensitivity import source
from learned_division_selector import Ranker
from learned_gsm_baseline import read,separate
from learned_trace_planner import MENTIONS,LIMIT
from neural_first_branch import pack,same_reference
from neural_trace_corpus import mentions
from paired_pointer_corpus import load
from train_constant_planner import CORE,batch


def per_family(data):
    families={}
    if len(data)%2:
        raise ValueError("paired rows must remain adjacent")
    for i in range(0,len(data),2):
        a,b=data[i:i+2]
        ma,mb=a[1],b[1]
        if ma["family"]!=mb["family"] or ma["story_index"]!=mb["story_index"] or ma["goal"]==mb["goal"]:
            raise ValueError("bad pair seal")
        families.setdefault(ma["family"],[]).append((a,b))
    return families


def exact_label(trace,values,constants):
    """Offline shifted reference label; never called by model scoring."""
    state={i:v for i,v in enumerate(values)}
    state.update({MENTIONS+i:Fraction(v) for i,v in enumerate(constants)})
    def get(ids):
        found={state[i] for i in ids}
        if len(found)!=1:
            raise ValueError("ambiguous after numeric shift")
        return next(iter(found))
    for i,(op,l,r) in enumerate(trace):
        a,b=get(l),get(r)
        if op==0:value=a+b
        elif op==1:value=a-b
        elif op==2:value=a*b
        elif op==3:value=a/b
        else:raise ValueError("bad reference action")
        state[CORE+i]=value
    return state[CORE+len(trace)-1]


def shifted(pairs,constants,offset=149):
    samples=Random(128081)
    result,matched,oracle={},{},{}
    for k in sorted(pairs):
        subset=samples.sample(pairs[k],100)
        block=[]; originals=[]; oracle_rows=[]
        for pair in subset:
            answers=[]
            for info,record in pair:
                q=record["question"]
                old=tuple(n for _,n in mentions(q,words=True))
                if len(old)!=len(info[1]) or exact_label(info[2],old,constants)!=Fraction(separate(record["answer"])[1]):
                    raise ValueError("wrong original reference")
                text=re.sub(r"[0-9]+",lambda m:str(int(m[0])+offset),q)
                actual=tuple(n for _,n in mentions(text,words=True))
                if len(actual)!=len(old):
                    raise ValueError("decimal/literal drift")
                y=exact_label(info[2],actual,constants)
                block.append(dict(question=text,answer=f"#### {y}"))
                originals.append(record)
                plan=[(o,l[0],r[0]) for o,l,r in info[2]]
                plan.extend([(4,0,0)]*(LIMIT-len(plan)))
                oracle_rows.append((tuple(plan),actual,y))
                answers.append(y)
            if len(set(answers))!=2:
                raise ValueError("shift collapsed the contrast")
        result[k]=block
        matched[k]=originals
        oracle[k]=oracle_rows
    return result,matched,oracle


@torch.no_grad()
def trace_sample(net,groups):
    out={}
    for i,(k,p) in enumerate(sorted(groups.items())):
        r=Random(87110+i).sample(p,100)
        seq=[x[0] for pair in r for x in pair]
        y=[]
        for j in range(0,len(seq),32):
            stream=seq[j:j+32]
            tok,positions,valid,*_=batch(stream,np.arange(len(stream)))
            plan=pack(*net(tok,positions,valid,LIMIT))
            y.extend(same_reference(a,b[2]) for a,b in zip(plan,stream,strict=True))
        out[k]=dict(rows=len(y),complete_program=sum(y),both_programs=sum(a and b for a,b in zip(y[::2],y[1::2],strict=True)))
    return out


def run(a):
    torch.set_num_threads(a.threads)
    start,cs=perf_counter(),process_time()
    _,v,c=load_checkpoint(a.weights[0])
    group=per_family(load(a.data,v,c["constants"],"held"))
    move,matched,oracle=shifted(group,c["constants"])
    svamp=[dict(question=r["Body"]+" "+r["Question"],answer=f'#### {r["Answer"]}') for r in source(a.svamp)]
    asdiv,counts=verified_rows(a.asdiv,a.gsm)
    external={"gsm":read(a.gsm,"test"),"svamp":svamp,"asdiv":asdiv,"goal_pairs":goal_pairs()}
    core=arithmetic(a.arithmetic)
    division=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        x=json.loads(str(z["metadata"]))
        if x["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("mismatched arithmetic components")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    scope={}
    constants=[Fraction(x) for x in c["constants"]]
    for k,rows in oracle.items():
        plans,values,answers=zip(*rows,strict=True)
        pred=replay_all(plans,values,constants,CORE,core,division)
        ok=[tag=="finished" and x==y for (tag,x),y in zip(pred,answers,strict=True)]
        scope[k]=dict(correct=sum(ok),both_in_pairs=sum(a and b for a,b in zip(ok[::2],ok[1::2],strict=True)))
    samples=Random(27089)
    selected={k:samples.sample(group[k],a.held_limit_per_family) for k in sorted(group)}
    results=[]
    caches={k:{} for k in [*group,*external,*("shift_"+x for x in move)]}
    for path in a.weights:
        obj=load_checkpoint(path)
        net,v2,c2=obj
        if v2!=v or c2["constants"]!=c["constants"]:
            raise ValueError("incomparable model contracts")
        s=dict(mode=c2.get("paired_context",c2.get("paired_replay","base")),seed=c2["seed"],weights_sha256=sha256(path.read_bytes()).hexdigest())
        s["held"]={k:evaluate(path,[r[1] for pair in pairs for r in pair],core,division,
                       with_indices=False,pairs=True,offline=False,batch_size=80,loaded=obj,arith_cache=caches[k])["counters"]["neural"]
                   for k,pairs in selected.items()}
        s["numeric_shift"]={k:evaluate(path,rows,core,division,pairs=True,offline=False,
                           batch_size=80,loaded=obj,arith_cache=caches["shift_"+k])["counters"]["neural"]
                            for k,rows in move.items()}
        s["matched_numeric_original"]={k:evaluate(path,rows,core,division,pairs=True,offline=False,
                          batch_size=80,loaded=obj,arith_cache=caches[k])["counters"]["neural"]
                                       for k,rows in matched.items()}
        s["trace_sample"]=trace_sample(net,group)
        s["external"]={k:evaluate(path,rows,core,division,pairs=k=="goal_pairs",offline=False,
                        batch_size=80,loaded=obj,arith_cache=caches[k])["counters"]["neural"]
                        for k,rows in external.items()}
        results.append(s)
    return dict(results=results,numeric_shift_oracle_only=scope,held_file_sha256=sha256((a.data/"held.jsonl").read_bytes()).hexdigest(),
                numeric_delta=149,numeric_pairs_per_family=100,held_pairs_per_family=a.held_limit_per_family,asdiv_filters=counts,
                wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cs,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","gsm","svamp","asdiv"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--held-limit-per-family",type=int,choices=(200,1200),default=1200)
    p.add_argument("--threads",type=int,choices=(1,2,3),default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("weights",type=Path,nargs="+")
    print(json.dumps(run(p.parse_args()),indent=2))

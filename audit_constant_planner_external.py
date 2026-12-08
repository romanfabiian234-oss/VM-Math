"""Score a trained constant planner on raw official questions, without gold programs."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from random import Random
from pathlib import Path
import time

import numpy as np
import torch

from audit_neural_plan_execution import arithmetic
from batched_neural_math import replay_all
from learned_division_selector import Ranker
from learned_gsm_baseline import Q as PROMPT,UNK,read,separate,tokens
from learned_trace_planner import MENTIONS,LIMIT,WORDS
from neural_trace_corpus import mentions
from train_constant_planner import ConstantFactor,CORE,batch


def goal_pairs():
    rng=Random(751703)
    out=[]
    for i in range(192):
        x,y=("Nora","Sam") if i%2 else ("Luis","Ella")
        a,b=rng.sample(range(20,64),2)
        k,l=rng.sample(range(3,16),2)
        if i%3==0:
            story=f"{x} began with {a} marbles and gave away {k}. {y} began with {b} and won {l} more."
            which="What is the number of marbles that {} has now?"
            gold=a-k,b+l
        elif i%3==1:
            story=f"{x} practiced for {a} minutes. {y} practiced for {b} minutes. Then {x} practiced {k} more minutes and {y} practiced {l} more minutes."
            which="How many minutes did {} practice in all?"
            gold=a+k,b+l
        else:
            story=f"{x} has {a} packets of {k} seeds. {y} has {b} packets of {l} seeds."
            which="How many seeds does {} have altogether?"
            gold=a*k,b*l
        if gold[0]==gold[1]:
            continue
        if i%4:
            for person,t in zip((x,y),gold,strict=True):
                out.append(dict(question=story+" "+which.format(person),answer=f"#### {t}"))
        else:
            out.append(dict(question=story+" "+which.format(x),answer=f"#### {gold[0]}"))
            out.append(dict(question=story+f" The shop listed item code {rng.randrange(100,900)}. "+which.format(x),
                            answer=f"#### {gold[0]}"))
    return out


def contrast():
    rng=Random(702181)
    out=[]
    for j in range(180):
        a,b=rng.sample(range(2,17),2)
        x,y=("Eric","Claire") if j%2 else ("Liam","Maya")
        year=rng.randrange(2001,2020)
        template=j%4
        if template==0:
            body=f"In {year}, {x} walked for {a} hours and {y} walked for {b} hours."
            ask="How many minutes did {} walk?"
            values=(a*60,b*60)
        elif template==1:
            body=f"{x} reads {a} pages every day, while {y} reads {b} pages every day."
            ask="How many pages does {} read in a full week?"
            values=(a*7,b*7)
        elif template==2:
            body=f"{x} orders {a} dozen eggs. {y} orders {b} dozen eggs."
            ask="What is the number of eggs ordered by {}?"
            values=(a*12,b*12)
        else:
            value=100*rng.randrange(2,11)
            body=f"{x} and {y} both start with {value} dollars. {x} receives {a} percent more and {y} receives {b} percent more."
            ask="How many extra dollars does {} receive?"
            values=(value*a//100,value*b//100)
        for n,k in zip((x,y),values):
            out.append({"question":body+" "+ask.format(n),"answer":f"#### {k}"})
    return out


@torch.no_grad()
def evaluate(params,qset,core,division,*,pairs=False,with_indices=False,arith_cache=None):
    with np.load(params,allow_pickle=False) as z:
        vocab=z["vocab"].tolist()
        contract=json.loads(str(z["metadata"]))
        if "goal_focus" in contract:
            from learned_goal_focus import GoalFocus
            net=GoalFocus(vocab,contract["goal_focus"]=="question")
        else:
            net=ConstantFactor(len(vocab),contract["arm"]=="enhanced")
        net.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in z.files if k not in {"vocab","metadata"}})
    net.eval()
    dictionary={w:i for i,w in enumerate(vocab)}
    use=contract["arm"]=="enhanced"
    constants=[Q(z) for z in contract["constants"]] if use else []
    bank=[]
    if arith_cache is None:
        arith_cache={}
    outcomes={mode:set() for mode in ("neural","offline_verify")}
    result={mode:Counter() for mode in outcomes}
    for j,row in enumerate(qset):
        q=row["question"]
        digits=mentions(q,words=contract["arm"]!="literal")
        u=[PROMPT,*[dictionary.get(w,UNK) for w in tokens(q)]]
        if not 1<=len(digits)<=MENTIONS or len(u)>WORDS:
            for k in result:
                result[k]["input_out_of_scope"]+=1
            continue
        idx=[1+len(tokens(q[:l])) for (l,_),_ in digits]
        if max(idx)>=len(u):
            for k in result:
                result[k]["input_out_of_scope"]+=1
            continue
        bank.append((j,(u,idx,[]),tuple(val for _,val in digits)))
    for k in range(0,len(bank),40):
        part=bank[k:k+40]
        data=[x[1] for x in part]
        tok,pos,used,*_=batch(data,np.arange(len(data)))
        success=[x.argmax(-1).tolist() for x in net(tok,pos,used,LIMIT)]
        programs=[tuple(zip(*trace,strict=True)) for trace in zip(*success,strict=True)]
        for mode,active in (("neural",core),("offline_verify",None)):
            results=replay_all(programs,[row[2] for row in part],constants,CORE,active,division,cache=arith_cache if active is not None else None)
            for (tag,pred),(i,_,_) in zip(results,part,strict=True):
                result[mode][tag]+=1
                try:
                    gold=Q(separate(qset[i]["answer"])[1])
                except (ValueError,ZeroDivisionError):
                    gold=None
                if tag=="finished" and gold is not None and pred==gold:
                    result[mode]["correct"]+=1
                    outcomes[mode].add(i)
    if pairs:
        for mode in result:
            result[mode]["both_in_pairs"]=sum(j in outcomes[mode] and j+1 in outcomes[mode]
                                               for j in range(0,len(qset),2))
    res=dict(questions=len(qset),weights_sha256=sha256(params.read_bytes()).hexdigest(),
             counters=result,config=contract)
    if with_indices:
        res["verified_indices"]={k:sorted(v) for k,v in outcomes.items()}
    return res


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("weights",type=Path,nargs="+")
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    probes=p.add_mutually_exclusive_group()
    probes.add_argument("--contrast",action="store_true")
    probes.add_argument("--goal-pairs",action="store_true")
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    args=p.parse_args()
    torch.set_num_threads(2)
    d=Ranker()
    with np.load(args.division,allow_pickle=False) as z:
        meta=json.loads(str(z["metadata"]))
        if meta["base_sha256"]!=sha256(args.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong arithmetic model")
        d.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    q=contrast() if args.contrast else goal_pairs() if args.goal_pairs else read(args.data,"test")
    f=arithmetic(args.arithmetic)
    t=time.perf_counter()
    cache={}
    result=[evaluate(k,q,f,d,pairs=args.contrast or args.goal_pairs,arith_cache=cache) for k in args.weights]
    print(json.dumps(dict(evaluations=result,wall_seconds=time.perf_counter()-t),indent=2))

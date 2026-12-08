"""Offline evidence for decimal composition on frozen chosen programs, not a planner."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import resource
from time import perf_counter,process_time

import numpy as np
import torch

from audit_blind_arithmetic_scope import gold
from audit_neural_plan_execution import arithmetic
from batched_neural_math import replay_all
from learned_division_selector import Ranker
from learned_fixedpoint_chain import replay_decimal
from learned_trace_planner import LIMIT
from neural_trace_corpus import mentions,WORD_VALUES
from train_constant_planner import CORE

BLIND_PIN="e524f9f5d13df4cff0189ade9e069e980ccee89b361f88fabf7733cf85a2ee98"


def actual_q(text):
    out=[]
    for (x,y),_ in mentions(text,words=True):
        raw=text[x:y].lower().replace(",","")
        if raw in WORD_VALUES:
            literal={"half":"0.5","quarter":"0.25"}.get(raw)
            if literal is None:
                literal=str(WORD_VALUES[raw])
            raw=literal
        out.append(raw)
    return tuple(out)


def blind_source(base):
    info=json.loads((base/"seal.json").read_text())
    rows=(base/"sealed.json").read_bytes()
    if sha256(rows).hexdigest()!=BLIND_PIN:
        raise ValueError("wrong sealed regression panel")
    ref={}
    for k in ("a","b","c"):
        p=base/f"individual_{k}.json"
        b=p.read_bytes()
        if sha256(b).hexdigest()!=info["shards"][p.name]:
            raise ValueError("unverified original answers")
        ref.update({r["id"]:r["expr"] for r in json.loads(b)})
    out=[]
    for r in json.loads(rows):
        observed=actual_q(r["question"])
        expression=ref[r["id"]]
        trace,value,_=gold(expression,list(map(Fraction,observed)))
        if value!=Fraction(r["answer"].removeprefix("#### ")):
            raise ValueError("reference changed")
        out.append((r["id"],trace,observed))
    return out


def random_source():
    r=Random(630119)
    out={k:[] for k in ("integer_chain","decimal_chain","mixed_ops","boundary")}
    def add(name,n,ops,raw):
        t=ops+[(4,0,0)]*(LIMIT-len(ops))
        out[name].append((f"{name}:{n}",t,tuple(raw)))
    for j in range(100):
        u,v,w,z=r.randint(40,95),r.randint(2,10),r.randint(1,30),r.choice([2,4,5,8,10,20,25])
        add("integer_chain",j,[(2,0,1),(1,CORE,2),(0,CORE+1,3)],map(str,(u,v,w,z)))
        units=f"{u//10}.{u%10}"
        rate=f"{v//10}.{v%10}"
        fee=f"0.{w:02d}"
        add("decimal_chain",j,[(2,0,1),(0,CORE,2),(3,CORE+1,3)],(units,rate,fee,str(z)))
        add("mixed_ops",j,[(3,0,1),(2,CORE,2),(0,CORE+1,3)],(str(z*u),str(z),rate,fee))
    for j,(a,b,op) in enumerate((
        ("1","3",3),("1","16",3),("1","8",3),("1","0",3),("99999999","1",0),
        ("1.003","1.004",1),("1.004","1.003",1),("0.123","0.124",2),
        ("9000000.001","1",0),("99999999","0.000",3),("90","100",3),("90","101",3),
        ("80","0.25",3),("0.001","0.001",2),("0.001","0.001",0))):
        add("boundary",j,[(op,0,1)],(a,b))
    return out


def run(a):
    torch.set_num_threads(a.threads)
    start,cpu=perf_counter(),process_time()
    panels=random_source()
    panels["blind_known_programs"]=blind_source(a.blind)
    core=arithmetic(a.arithmetic)
    division=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong core used for division")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    result={}
    for key,rows in panels.items():
        ids,plan,raw=zip(*rows,strict=True)
        values=[tuple(map(Fraction,x)) for x in raw]
        oracle=replay_all(plan,values,[],CORE,None,None)
        t=perf_counter()
        old=replay_all(plan,values,[],CORE,core,division)
        wall_old=perf_counter()-t
        t=perf_counter()
        got=replay_decimal(plan,raw,CORE,core,division)
        wall_decimal=perf_counter()-t
        def token(r):
            s,v=r
            return Fraction(v) if s=="finished" and v is not None else None
        y=list(map(token,oracle))
        prev=list(map(token,old));cur=list(map(token,got))
        good={i for i,x,z in zip(ids,cur,y,strict=True) if x is not None and x==z}
        initial={i for i,x,z in zip(ids,prev,y,strict=True) if x is not None and x==z}
        result[key]=dict(n=len(rows),old_correct=len(initial),new_correct=len(good),gained=len(good-initial),
                         lost=len(initial-good),lost_ids=sorted(initial-good),
                         wrong_accepted=sum(x is not None and x!=z for x,z in zip(cur,y,strict=True)),
                         old_status=Counter(s for s,_ in old),new_status=Counter(s for s,_ in got),
                         wall_old_seconds=wall_old,wall_decimal_seconds=wall_decimal)
    return dict(results=result,blind_sha256=BLIND_PIN,synthetic_sha256=sha256(json.dumps(random_source(),sort_keys=True).encode()).hexdigest(),
                wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--blind",type=Path,default=Path("experiments/blind_math"))
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2,sort_keys=True))

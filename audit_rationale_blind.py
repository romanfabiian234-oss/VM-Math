"""Small independent three-step author holdout for the rationale experiment."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from audit_blind_arithmetic import expression
from audit_blind_arithmetic_scope import gold
from audit_constant_planner_external import evaluate,load_checkpoint
from audit_neural_plan_execution import arithmetic
from audit_typed_quantities import internal
from batched_neural_math import replay_all
from learned_division_selector import Ranker
from learned_gsm_baseline import Q,UNK,tokens
from learned_trace_planner import MENTIONS,WORDS
from neural_trace_corpus import mentions
from train_constant_planner import CORE


def rows(a,b,pin):
    manifest=json.loads(pin.read_text())
    out=[];ids=set()
    for f in (a,b):
        data=f.read_bytes()
        if sha256(data).hexdigest()!=manifest["sources"][f.name]:
            raise ValueError("blind shard does not match the manifest")
        rs=json.loads(data)
        if len(rs)!=8:
            raise ValueError("wrong blind shard count")
        for r in rs:
            ident=r["id"]
            if ident in ids:
                raise ValueError("duplicate blind ID")
            ids.add(ident)
            if ident in manifest["excluded"]:
                continue
            text=r["question"]
            x,d,o=expression(r["expr"])
            if not text.endswith("?") or len(o)!=3 or x!=Fraction(r["answer"]) or not 0<x<=50000:
                raise ValueError("wrong format for independent three-step test")
            observed=tuple(n for _,n in mentions(text,words=True))
            if any(observed.count(y)!=1 for y in d) or x in observed:
                raise ValueError("invalid independent numeric provenance")
            plan,expected,e=gold(r["expr"],list(observed))
            if expected!=x or any(a!="integer_in_scope" for a in e):
                raise ValueError("gold path scope differs from preregistration")
            out.append(dict(id=ident,question=text,answer=f"#### {x}",visible=observed,plan=plan))
    if set(manifest["excluded"])-ids or len(out)<12:
        raise ValueError("incomplete confirmation panel")
    return out,manifest


def data_for(vocab,records):
    v={x:i for i,x in enumerate(vocab)}
    x=[]
    for r in records:
        q=r["question"];p=[1+len(tokens(q[:span[0]])) for span,_ in mentions(q,words=True)]
        seq=[Q,*[v.get(t,UNK) for t in tokens(q)]]
        z=[(op,(a,),(b,)) for op,a,b in r["plan"] if op!=4]
        if not 1<=len(p)<=MENTIONS or len(seq)>WORDS:
            raise ValueError("an authored case exceeds model input contract")
        x.append((seq,p,z))
    return x


def run(a):
    torch.set_num_threads(a.threads)
    start=time.perf_counter()
    r,manifest=rows(a.a,a.b,a.manifest)
    ref=[Fraction(x["answer"].removeprefix("#### ")) for x in r]
    core=arithmetic(a.arithmetic)
    d=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("arithmetic bundle mismatch")
        d.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    verified=replay_all([x["plan"] for x in r],[x["visible"] for x in r],[],CORE,core,d)
    coverage=sum(tag=="finished" and value==y for (tag,value),y in zip(verified,ref,strict=True))
    result={}
    q=[dict(question=x["question"],answer=x["answer"]) for x in r]
    shared_cache={}
    for w in a.weights:
        obj=load_checkpoint(w)
        net,v,c=obj
        arm=c.get("authentic_rationale_observer","baseline")
        key=f'{c["seed"]}:{arm}'
        y=evaluate(w,q,core,d,offline=False,with_indices=True,arith_cache=shared_cache,loaded=obj)
        result[key]=dict(weights_sha256=y["weights_sha256"],neural=y["counters"]["neural"],
                         exact_answers_ids=[r[i]["id"] for i in y["verified_indices"]["neural"]],
                         program=internal(net,data_for(v,r)))
    if set(result)!={f"{s}:{a}" for s in (37,83) for a in ("baseline","detached","linked")}:
        raise ValueError("incomplete independent comparison")
    return dict(n=len(r),correct_given_verified_program=coverage,scope_status=Counter(t for t,_ in verified),
                manifest=manifest,results=result,elapsed_seconds=time.perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("a","b","manifest"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("weights",nargs=6,type=Path)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2,sort_keys=True))

"""Matched bounded exact-replay evaluation for learned goal-driven register edits."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from neural_register_goal_runtime import validate_row,independent_replay,search,beam_baseline
from train_value_support_verifier import atom


def cases(a):
    if a.smoke:
        raw=[dict(id="goal-positive",parent="goal-positive",family="control",
               initial=[3,2,9,0,0,0],menu=[["+",3,0,1],["-",3,0,1]],goal=[[3,5]],cap=2,witness=[0]),
             dict(id="goal-no-proof",parent="goal-no-proof",family="control",
               initial=[3,2,9,0,0,0],menu=[["+",3,0,1],["-",3,0,1]],goal=[[4,5]],cap=2,
               expected="no_proof",witness=[])]
        return raw,None
    if a.fixture is None:
        from vm_register_goal_training import development_rows
        raw=development_rows(500+a.seed,a.parents)
        return raw,sha256(json.dumps(raw,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    body=a.fixture.read_bytes();h=sha256(body).hexdigest()
    if h!=a.fixture_sha:raise ValueError("independent goal fixture differs")
    data=json.loads(body)["rows"]
    if len(data)!=a.expected_rows:raise ValueError("independent goal fixture inventory")
    return data,h


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    cpu=process_time()
    raw,digest=cases(a)
    _,backend,routes,*_=load_stack(a.stack,a.seed)
    meta=None;weights=None;scorer=None
    if a.weights is not None:
        if a.successors:
            from train_neural_register_goal_value import load_policy,score_successors as score_policy
        else:
            from train_neural_register_goal import load_policy,score_policy
        model,meta=load_policy(a.weights)
        if meta["seed"]!=a.seed:raise ValueError("wrong trained goal seed")
        weights=sha256(a.weights.read_bytes()).hexdigest()
        scorer=score_policy
    def scripted(_,state,menu,goal):
        if state[3]==5:
            return [-2.,-2.,6.]
        return [5.,-2.,-3.]
    details=[];totals=defaultdict(Counter);parents=defaultdict(list)
    membership=set()
    for r in raw:
        x,m,g,d=validate_row(r)
        if r["id"] in membership:raise ValueError("duplicate sealed row")
        membership.add(r["id"])
        supported=r.get("expected","reachable")=="reachable"
        if supported:
            if independent_replay(x,m,r["witness"],g,d) is None:
                raise ValueError("independent witness not certifiable: "+r["id"])
        elif r["witness"] not in (None,[]):
            raise ValueError("negative control has asserted witness")
        public={k:r[k] for k in ("initial","menu","goal","cap")}
        t=perf_counter()
        if a.smoke:
            z=search(public,scripted,None,backend,routes,beam_width=2,expansion_cap=8,trace=True)
        elif scorer is None:
            z=beam_baseline(public,backend,routes,beam_width=a.beam,expansion_cap=a.budget,trace=True,
                            reserve_depth=a.successors)
        else:
            if a.successors:
                from neural_register_goal_successor_runtime import search_successors
                z=search_successors(public,scorer,model,backend,routes,beam_width=a.beam,
                                    expansion_cap=a.budget,trace=True)
            else:
                z=search(public,scorer,model,backend,routes,beam_width=a.beam,expansion_cap=a.budget,trace=True)
        spent=perf_counter()-t
        accepted=z["status"]=="solved"
        checked=independent_replay(x,m,z["path"],g,d) if accepted else None
        exact=accepted and checked is not None and list(checked[-1])==z["final"] and supported
        if z["expanded"]>(8 if a.smoke else a.budget):
            raise ValueError("model exceeded measured expansion budget")
        if z["status"]=="refused" and z["final"] is not None:
            raise ValueError("model exposed an unverified register")
        if accepted and not exact:
            raise ValueError("unsafe accepted goal program")
        v=dict(rows=1,positive=int(supported),exact_positive=int(exact),
               refused=int(not accepted),false_accept=int(not supported and accepted),
               expansions=z["expanded"],scores=z["scored"],wall_seconds=spent)
        groups=["total",r["family"],f"goal_width_{len(g)}"]
        if r.get("stratum") is not None:
            groups.append("detour_stratum:"+r["stratum"])
        for flag in groups:totals[flag].update(v)
        if supported:parents[r["parent"]].append(exact)
        details.append(dict(id=r["id"],parent=r["parent"],family=r["family"],expected=supported,
           result=z["status"],reason=z["reason"],expanded=z["expanded"],scored=z["scored"],
           actions=z["path"],final=z["final"],exact=bool(exact),witness_steps=len(r.get("witness") or ()),
           stratum=r.get("stratum")))
    pair={k:dict(rows=len(v),complete=len(v)==2 and all(v)) for k,v in parents.items()}
    if a.smoke and not (totals["total"]["exact_positive"]==1 and totals["total"]["refused"]==1):
        raise ValueError("integration smoke did not verify full model-STOP certificate behavior")
    atom(a.out,dict(results=totals,details=details,parents=pair,complete_pairs=sum(q["complete"] for q in pair.values()),
        fixture_sha256=digest,weights_sha256=weights,config=meta,mode="smoke" if a.smoke else (
            "beam" if scorer is None else "learned"),beam=a.beam,budget=a.budget,
        cpu_seconds=process_time()-cpu,seed=a.seed,reserve_depth=a.successors,gate=totals["total"]["false_accept"]==0))
    print(json.dumps({k:totals['total'][k] for k in ("rows","positive","exact_positive","expansions","scores")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path)
    p.add_argument("--fixture",type=Path)
    p.add_argument("--fixture-sha")
    p.add_argument("--expected-rows",type=int,default=52)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--beam",type=int,choices=(3,8),default=3)
    p.add_argument("--budget",type=int,choices=(96,192),default=96)
    p.add_argument("--successors",action="store_true")
    p.add_argument("--parents",type=int,default=24)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())

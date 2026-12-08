"""Blind raw-English planning audit with a shared frozen learned arithmetic executor."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import perf_counter,process_time

DECIMAL=re.compile(r"[0-9]+",re.ASCII)


def physical(row):
    text=row["text"]
    if not isinstance(text,str) or not 1<=len(text)<=1400:
        raise ValueError("unbounded raw story")
    spans=list(DECIMAL.finditer(text))
    if not 1<=len(spans)<=16 or any(len(m[0])>2 for m in spans):
        raise ValueError("unbounded decimal inventory")
    return text,[int(m[0]) for m in spans]


def validate_plan(plan,n,*,strict=True):
    if not isinstance(plan,(tuple,list)) or len(plan)!=5 or any(type(v) is not int for v in plan):
        raise ValueError("expected five typed plan fields")
    a,s,b,t,c=plan
    if (not 0<=a<n or s not in (-1,0,1) or t not in (-1,0,1) or
        not 0<=b<n or not 0<=c<n or (strict and len({a,b,c})!=3)):
        raise ValueError("unavailable physical pointer or illegal operation")
    return list(plan)


def exact_offline(numbers,plan):
    """Separate scoring arithmetic, never supplied to the recognizer/executor."""
    a,s,b,t,c=validate_plan(plan,len(numbers))
    first=numbers[a]+s*numbers[b]
    answer=first+t*numbers[c]
    if not all(-31<=v<=31 for v in (numbers[a],numbers[b],numbers[c],first,answer)):
        raise ValueError("authored arithmetic leaves frozen ordinal scope")
    return answer,first


def weak_heuristic(text):
    """Frozen deliberately weak proximity control: first opening, last two numerals.

    Reads only nearby verb cues; not a parser for actors, chronology, or scope.
    """
    nums=list(DECIMAL.finditer(text))
    if len(nums)<3 or re.search(r"\b(?:without a count|not recorded|no opening count|conflicting|no record is known)\b",text.lower()):
        return None
    def sign(m):
        line=text[:m.start()].rsplit(".",1)[-1].lower()
        choices=[]
        for pattern,s in ((r"\b(?:added|brought|received|delivered|replaced|got|returned)\b",1),
                          (r"\b(?:took|removed|withdrew|shipped|sent)\b",-1)):
            choices.extend((z.end(),s) for z in re.finditer(pattern,line))
        return max(choices,default=(-1,1))[1]
    return [0,sign(nums[-2]),len(nums)-2,sign(nums[-1]),len(nums)-1]


def assess_stories(rows,scorer,executor,*,mode):
    if mode not in ("model","known","heuristic") or not 1<=len(rows)<=512:
        raise ValueError("invalid story evaluator arm or size")
    seal=[]
    ids=set()
    for row in rows:
        identity,parent=row["id"],row["parent"]
        if not isinstance(identity,str) or identity in ids or not isinstance(parent,str):
            raise ValueError("invalid or duplicate story identity")
        ids.add(identity)
        text,nums=physical(row)
        gold=row["plan"];answer=row["answer"]
        if row["status"]=="unique":
            calc,_=exact_offline(nums,gold)
            if type(answer) is not int or answer!=calc:
                raise ValueError(f"sealed arithmetic mismatch: {identity}")
        elif row["status"]!="unknown" or gold is not None or answer is not None:
            raise ValueError("unknown story may not assert a plan or answer")
        seal.append((row,text,nums))
    totals=defaultdict(Counter)
    per_parent=defaultdict(list)
    details=[]
    for row,text,nums in seal:
        gold=row["plan"];target=row["answer"]
        cw,cc=perf_counter(),process_time()
        # Only the named upper bound bypasses the raw-text planner.
        plan=gold if mode=="known" else scorer(text)
        wall,pcpu=perf_counter()-cw,process_time()-cc
        used=plan is not None
        if used:
            # Reuse can be emitted by independent pointer heads; do not silently
            # change it or stop the benchmark. The actual executor must refuse it.
            plan=validate_plan(plan,len(nums),strict=False)
            a,b=process_time(),perf_counter()
            packet=executor(text,plan)
            ecpu,ewall=process_time()-a,perf_counter()-b
            if packet.get("certificate",False) is not False:
                raise ValueError("uncertified learned arithmetic cannot be an exact proof")
        else:
            packet={"status":"abstained","answer":None,"learned_steps":0}
            ecpu=ewall=0.
        actual=packet["answer"];state=packet["status"]
        if (state=="ok" and (type(actual) is not int or not -31<=actual<=31)) or (
            state!="ok" and actual is not None):
            raise ValueError("partial learned result or output outside bounded scope")
        steps=packet["learned_steps"]
        if type(steps) is not int or not 0<=steps<=2:
            raise ValueError("unexpected learned arithmetic steps")
        known=gold is not None
        plan_hit=(plan==gold)
        answer_hit=known and state=="ok" and actual==target
        full=(plan_hit and answer_hit) if known else not used
        same_value_wrong_plan=answer_hit and not plan_hit
        group=("total",row["status"],"family:"+row["family"])
        for k in group:
            totals[k].update(rows=1,full=full,positive=int(known),full_positive=known and full,
              plan_exact=plan_hit,plan_exact_positive=known and plan_hit,answer_exact_positive=answer_hit,
              answer_only_wrong_plan=same_value_wrong_plan,
              false_accept=(not known and state=="ok"),unsafe_attempt=(not known and used),
              wrong_answer=(known and state=="ok" and actual!=target),
              invalid_plan_refused=used and state=="invalid",positive_refusal=known and state!="ok",
              arithmetic_steps=steps,planner_wall_seconds=wall,planner_cpu_seconds=pcpu,
              executor_wall_seconds=ewall,executor_cpu_seconds=ecpu)
        if known and used:
            for label,index in (("opening_pointer",0),("first_operator",1),("first_event_pointer",2),
                                ("second_operator",3),("second_event_pointer",4)):
                for k in group:
                    totals[k][label+"_exact"]+=plan[index]==gold[index]
        per_parent[row["parent"]].append((full,known,plan_hit))
        details.append(dict(id=row["id"],parent=row["parent"],family=row["family"],status=row["status"],
                            expected_plan=gold,predicted_plan=plan,target=target,prediction=actual,
                            runtime=state,reason=packet.get("reason"),full=full,
                            numeric_correct_wrong_plan=same_value_wrong_plan,learned_steps=steps))
    pairs={p:dict(rows=len(rr),full=len(rr)==2 and all(a for a,_,_ in rr),
                  all_supported=len(rr)==2 and all(b for _,b,_ in rr),
                  exact_plans=len(rr)==2 and all(c for _,_,c in rr))
           for p,rr in per_parent.items()}
    return dict(results=totals,parents=pairs,
                complete_pairs=sum(v["full"] for v in pairs.values()),
                complete_plan_pairs=sum(v["exact_plans"] for v in pairs.values()),
                supported_pairs=sum(v["all_supported"] for v in pairs.values()),details=details)


def run(a):
    w,c=perf_counter(),process_time()
    raw=a.fixture.read_bytes()
    if len(raw)>1_000_000 or sha256(raw).hexdigest()!=a.fixture_sha:
        raise ValueError("sealed natural panel digest changed")
    data=json.loads(raw);rows=data["rows"] if isinstance(data,dict) else data
    if len(rows)!=a.expected_rows:
        raise ValueError("wrong sealed natural panel size")
    import torch
    from neural_transfer_story import collate,execute_plan
    from train_neural_hidden_rule_ordinal_atoms import load_model as load_executor
    router_version=getattr(a,"router_version",1)
    if router_version==2:
        from train_neural_transfer_story_relational_v2 import load_model
    else:
        from train_neural_transfer_story import load_model

    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    arithmetic,executor_cfg=load_executor(a.executor)
    if a.weights is not None:
        model,cfg=load_model(a.weights)
        if cfg["seed"]!=a.seed:
            raise ValueError("wrong learned routing seed")
        def scorer(text):
            with torch.inference_mode():
                values=model(**collate([text]))
            keys=("answerable","initial","op1","event1","op2","event2")
            if any(not torch.isfinite(values[k]).all() for k in keys):
                raise ValueError("non-finite learned plan logit")
            chosen=[int(values[k][0].argmax()) for k in keys]
            return [chosen[1],chosen[2]-1,chosen[3],chosen[4]-1,chosen[5]] if chosen[0]==1 else None
    else:
        cfg=None
        scorer=weak_heuristic if a.mode=="heuristic" else None
    z=assess_stories(rows,scorer,lambda text,plan:execute_plan(arithmetic,text,plan),mode=a.mode)
    z.update(seed=a.seed,mode=a.mode,router_version=router_version,config=cfg,fixture_sha256=a.fixture_sha,
             weights_sha256=sha256(a.weights.read_bytes()).hexdigest() if a.weights else None,
             executor_sha256=sha256(a.executor.read_bytes()).hexdigest(),executor_config=executor_cfg,
             wall_seconds=perf_counter()-w,cpu_seconds=process_time()-c,
             methodology="raw text only to plan scorer; same frozen ordinal executor after any accepted plan")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=None
    try:
        with NamedTemporaryFile(mode="w",encoding="utf8",dir=a.out.parent,delete=False) as f:
            tmp=Path(f.name);json.dump(z,f,indent=2,allow_nan=False);f.write("\n")
            f.flush();os.fsync(f.fileno())
        os.link(tmp,a.out)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)
    print(json.dumps({"mode":a.mode,"seed":a.seed,"complete_pairs":z["complete_pairs"],"results":z["results"]}))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True,choices=(37,83))
    p.add_argument("--weights",type=Path)
    p.add_argument("--router-version",type=int,choices=(1,2),default=1)
    p.add_argument("--executor",type=Path,required=True)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--fixture-sha",required=True)
    p.add_argument("--expected-rows",type=int,required=True)
    p.add_argument("--mode",choices=("model","known","heuristic"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    a=p.parse_args()
    if bool(a.weights)!=(a.mode=="model"):
        p.error("only model mode takes a routing checkpoint")
    run(a)

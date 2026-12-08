"""Matched frozen transfer-pointer assignment with exact program/answer scoring."""

from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter,process_time

from audit_neural_transfer_story import DECIMAL,assess_stories,validate_plan

MODES=("baseline","strict","guarded")


def collision(plan):
    slots=[plan[i] for i in (0,2,4) if plan[i]!=-1]
    return len(set(slots))!=len(slots)


def check_receipt(receipt,n,mode):
    if not isinstance(receipt,dict):
        raise ValueError("expected a typed assignment receipt")
    status=receipt["status"]
    if status=="head_refused":
        if receipt.get("plan") is not None or receipt.get("combinations_scored",0):
            raise ValueError("unchanged answerability gate may not route an assignment")
        return receipt
    if status not in ("selected","refused"):
        raise ValueError("unknown assignment status")
    raw=validate_plan(receipt["unconstrained_plan"],n,strict=False)
    original=collision(raw)
    if receipt["original_collision"] is not original:
        raise ValueError("mislabelled original pointer collision")
    count=receipt["combinations_scored"]
    tried=receipt.get("combinations_considered",count)
    if (type(count) is not int or type(tried) is not int or
            not 0<=count<=tried<=(min(n,12)+(n<3))**3):
        raise ValueError("assignment combinations outside bounded inventory")
    chosen=receipt["plan"]
    if status=="refused":
        if chosen is not None:raise ValueError("refused assignment emitted plan")
    elif chosen is None:
        raise ValueError("selected assignment missing plan")
    else:
        if mode!="baseline" and any(chosen[i]==-1 for i in (2,4)):
            if (len(chosen)!=5 or any(type(v) is not int for v in chosen) or n>=3 or
                    any(chosen[j]==-1 and chosen[j-1]!=0 for j in (2,4))):
                raise ValueError("absent pointer isn't a lawful neutral event")
            validate_plan([chosen[0],chosen[1],max(chosen[2],0),
                           chosen[3],max(chosen[4],0)],n,strict=False)
            if collision(chosen):raise ValueError("selected physical pointer collision")
        else:
            chosen=validate_plan(chosen,n,strict=mode!="baseline")
        if (chosen[1],chosen[3])!=(raw[1],raw[3]):
            raise ValueError("assignment changed fixed operation logits")
        if mode=="baseline" and chosen!=raw:
            raise ValueError("unconstrained baseline changed head argmaxes")
        if receipt.get("changed") is not (chosen!=raw):
            raise ValueError("incorrect action-change receipt")
    for key in ("relative_probability","joint_log_probability"):
        x=receipt.get(key)
        if x is not None and (type(x) not in (int,float) or not isfinite(x)):
            raise ValueError("non-finite assignment score receipt")
    return receipt


def assess_assignments(rows,choose,execute,*,mode):
    if mode not in MODES:
        raise ValueError("unknown matched pointer policy")
    receipts=[]
    def raw_only(text):
        n=len(DECIMAL.findall(text))
        x=check_receipt(choose(text,mode=mode),n,mode)
        receipts.append((x,n))
        p=x.get("plan")
        if p is None:return None
        # The pre-existing evaluator accepts only concrete pointers. A neutral
        # absent-slot proposal cannot equal a concrete gold plan. Transport it
        # with a distinct sentinel surrogate solely inside that scorer;
        # neither actual execution nor persisted output sees the surrogate.
        if -1 in (p[2],p[4]):
            return [p[0],p[1],p[0] if p[2]==-1 else p[2],p[3],p[0] if p[4]==-1 else p[4]]
        return p
    def actual_execute(text,unused_plan):
        return execute(text,receipts[-1][0]["plan"])
    out=assess_stories(rows,raw_only,actual_execute,mode="model")
    cells=defaultdict(Counter)
    for (x,n),r in zip(receipts,out["details"],strict=True):
        input_bad=bool(x.get("original_collision",False))
        choice=x.get("plan")
        solved=r["runtime"]=="ok"
        selected=choice is not None
        output_bad=selected and collision(choice)
        invalid_refused=r["runtime"]=="invalid"
        changed=selected and bool(x.get("changed",False))
        count=x.get("combinations_scored",0)
        considered=x.get("combinations_considered",count)
        unknown=r["status"]=="unknown"
        valid_wrong=solved and not output_bad and (unknown or choice!=r["expected_plan"] or
                                                  r["prediction"]!=r["target"])
        values=dict(rows=1,head_refused=x["status"]=="head_refused",
                    assignment_refused=x["status"]=="refused",assignment_selected=selected,
                    unconstrained_collision=input_bad,selected_collision=output_bad,
                    invalid_source_refused=invalid_refused and output_bad,
                    collision_repaired=input_bad and selected and not output_bad,
                    plan_changed=changed,runtime_accepted=solved,valid_but_wrong_accept=valid_wrong,
                    valid_but_wrong_positive=valid_wrong and not unknown,
                    unknown_false_accept=unknown and solved,
                    combinations_scored=count,combinations_considered=considered,
                    numeric_candidates=n,effective_collision=x.get("effective_collision",False))
        for group in ("total",r["status"],"family:"+r["family"]):
            c=cells[group]
            c.update(values)
            c["max_combinations_scored"]=max(c["max_combinations_scored"],count)
            c["max_combinations_considered"]=max(c["max_combinations_considered"],considered)
            c["max_numeric_inventory"]=max(c["max_numeric_inventory"],n)
        r.update(predicted_plan=choice,assignment_status=x["status"],assignment_reason=x.get("reason"),
                 unconstrained_plan=x.get("unconstrained_plan"),
                 unconstrained_collision=input_bad,assignment_changed=changed,
                 proposed_collision=output_bad,valid_but_wrong_accept=valid_wrong,
                 combinations_scored=count,combinations_considered=considered,
                 relative_probability=x.get("relative_probability"),
                 joint_log_probability=x.get("joint_log_probability"))
    out["assignment"]=cells
    return out


def run(a):
    c,w=process_time(),perf_counter()
    if a.fixture is not None:
        raw=a.fixture.read_bytes()
        if len(raw)>1_000_000 or sha256(raw).hexdigest()!=a.fixture_sha:
            raise ValueError("sealed transfer fixture changed")
        d=json.loads(raw);rows=d["rows"] if isinstance(d,dict) else d
        if len(rows)!=a.expected_rows:
            raise ValueError("sealed transfer fixture count changed")
        digest=a.fixture_sha
    else:
        from vm_neural_transfer_story_data import development_rows
        rows=development_rows(a.seed,parents=a.parents)
        digest=sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    import torch
    from neural_transfer_story import collate,execute_plan
    from neural_transfer_pointer_assignment import assign
    from train_neural_transfer_story import load_model
    from train_neural_hidden_rule_ordinal_atoms import load_model as load_executor
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    model,cfg=load_model(a.weights)
    arithmetic,executor_cfg=load_executor(a.executor)
    if cfg["seed"]!=a.seed:
        raise ValueError("wrong matching planner seed")

    def choose(text,*,mode):
        with torch.inference_mode():
            logits=model(**collate([text]))
        if int(logits["answerable"][0].argmax())==0:
            return dict(status="head_refused",reason="original_answerability_gate",plan=None)
        return assign(logits,row=0,num_count=len(DECIMAL.findall(text)),mode=mode)

    result=assess_assignments(rows,choose,lambda text,plan:execute_plan(arithmetic,text,plan),mode=a.mode)
    result.update(mode=a.mode,seed=a.seed,config=cfg,executor_config=executor_cfg,
                  fixture_sha256=digest,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
                  executor_sha256=sha256(a.executor.read_bytes()).hexdigest(),
                  cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
                  methodology="same heads, answer gate, and ordinal executor; only pointer assignment changes")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    p=None
    try:
        with NamedTemporaryFile(mode="w",encoding="utf8",dir=a.out.parent,delete=False) as f:
            p=Path(f.name);json.dump(result,f,allow_nan=False,indent=2);f.write("\n")
            f.flush();os.fsync(f.fileno())
        os.link(p,a.out)
    finally:
        if p is not None:p.unlink(missing_ok=True)
    print(json.dumps(dict(mode=a.mode,seed=a.seed,complete_pairs=result["complete_pairs"],
                          results=result["results"],assignment=result["assignment"])))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True,choices=(37,83))
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--executor",type=Path,required=True)
    p.add_argument("--fixture",type=Path)
    p.add_argument("--fixture-sha")
    p.add_argument("--expected-rows",type=int)
    p.add_argument("--parents",type=int,default=32)
    p.add_argument("--mode",choices=MODES,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    a=p.parse_args()
    if a.fixture is not None and not (a.fixture_sha and a.expected_rows):
        p.error("sealed fixture requires SHA and expected rows")
    run(a)

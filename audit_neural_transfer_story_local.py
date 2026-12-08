"""Matched local-role vs control transfer evaluation on raw narrative inputs."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter,process_time

from audit_neural_transfer_story import assess_stories,DECIMAL,validate_plan,weak_heuristic


def assess_local(rows,scorer,executor,*,gate="enforce"):
    if gate not in ("enforce","ignore"):
        raise ValueError("unknown answerability gate")
    receipts=[]
    def visible(text):
        r=scorer(text,require_answerable=gate=="enforce")
        n=len(DECIMAL.findall(text))
        p=r["plan"]
        accepted=r["predicted_answerable"]
        if type(accepted) is not bool or (gate=="enforce" and not accepted and p is not None):
            raise ValueError("invalid answerability gate receipt")
        if p is not None:
            p=validate_plan(p,n)
        comp=r.get("combinations_considered",0)
        legal=r.get("combinations_scored",0)
        if (type(comp) is not int or type(legal) is not int or not 0<=legal<=comp<=n**3):
            raise ValueError("pointer scoring work outside physical inventory")
        receipts.append((r,n,p,comp,legal))
        return p
    z=assess_stories(rows,visible,executor,mode="model")
    counts=defaultdict(Counter)
    for (r,n,p,comp,legal),row in zip(receipts,z["details"],strict=True):
        known=row["status"]=="unique"
        success=row["runtime"]=="ok"
        attempted=p is not None
        for group in ("total",row["status"],"family:"+row["family"]):
            c=counts[group]
            c.update(rows=1,head_acceptances=r["predicted_answerable"],actual_attempts=attempted,
                head_answerability_exact=r["predicted_answerable"]==known,
                abstention_after_head_accept=r["predicted_answerable"] and not attempted,
                false_accept=not known and success,valid_wrong_plan=success and p!=row["expected_plan"],
                original_collision=bool(r.get("original_collision",False)),
                changed=bool(r.get("changed",False)),combinations_considered=comp,
                combinations_scored=legal)
            c["max_numeric_inventory"]=max(c["max_numeric_inventory"],n)
            c["max_combinations_considered"]=max(c["max_combinations_considered"],comp)
        row.update(predicted_answerable=r["predicted_answerable"],routing_reason=r.get("reason"),
                   combinations_considered=comp,combinations_scored=legal,
                   unconstrained_plan=r.get("unconstrained_plan"))
    z.update(local_assignment=counts,answerability_gate=gate)
    return z


def run(a):
    w,c=perf_counter(),process_time()
    if a.fixture:
        raw=a.fixture.read_bytes()
        if len(raw)>1_000_000 or sha256(raw).hexdigest()!=a.fixture_sha:
            raise ValueError("sealed independent story fixture changed")
        d=json.loads(raw);rows=d["rows"] if isinstance(d,dict) else d
        if len(rows)!=a.expected_rows:
            raise ValueError("incorrect independent row count")
        digest=a.fixture_sha
    else:
        from vm_neural_transfer_story_expanded_data import development_rows
        rows=development_rows(a.seed,parents=a.parents)
        digest=sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest()

    import torch
    from neural_transfer_story import execute_plan
    from train_neural_hidden_rule_ordinal_atoms import load_model as load_executor
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    arithmetic,executor_cfg=load_executor(a.executor)
    def execute(text,p):return execute_plan(arithmetic,text,p)

    cfg=None
    version=getattr(a,"router_version",3)
    if a.mode=="model":
        from neural_transfer_story_local_roles import choose
        if version in (4,5):
            from neural_transfer_story_subword import collate
            if version==5:
                from train_neural_transfer_story_warmup_v5 import load_model
            else:
                from train_neural_transfer_story_subword_v4 import load_model
        else:
            from neural_transfer_story_local_roles import collate
            from train_neural_transfer_story_local_v3 import load_model
        net,cfg=load_model(a.weights)
        if cfg["seed"]!=a.seed:raise ValueError("wrong local-role seed")

        def score(text,*,require_answerable):
            with torch.inference_mode():
                tokens=collate([text],arm=("shared" if version==5 else cfg["arm"])) if version in (4,5) else collate([text])
                logits=net(**tokens)
                return choose(logits,num_count=len(DECIMAL.findall(text)),
                              require_answerable=require_answerable)

        result=assess_local(rows,score,execute,gate=a.answerability)
    else:
        result=assess_stories(rows,weak_heuristic if a.mode=="heuristic" else None,execute,mode=a.mode)
    result.update(mode=a.mode,router_version=version,seed=a.seed,fixture_sha256=digest,config=cfg,executor_config=executor_cfg,
                  executor_sha256=sha256(a.executor.read_bytes()).hexdigest(),
                  weights_sha256=sha256(a.weights.read_bytes()).hexdigest() if a.weights else None,
                  wall_seconds=perf_counter()-w,cpu_seconds=process_time()-c,
                  methodology="identical local constrained decoder and frozen learned arithmetic; raw text only")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    temp=None
    try:
        with NamedTemporaryFile(mode="w",encoding="utf8",dir=a.out.parent,delete=False) as f:
            temp=Path(f.name);json.dump(result,f,indent=2,allow_nan=False);f.write("\n")
            f.flush();os.fsync(f.fileno())
        os.link(temp,a.out)
    finally:
        if temp is not None:temp.unlink(missing_ok=True)
    print(json.dumps({"mode":a.mode,"seed":a.seed,"complete_pairs":result["complete_pairs"],
                      "results":result["results"]}))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True,choices=(37,83))
    p.add_argument("--weights",type=Path)
    p.add_argument("--router-version",type=int,choices=(3,4,5),default=3)
    p.add_argument("--executor",type=Path,required=True)
    p.add_argument("--fixture",type=Path)
    p.add_argument("--fixture-sha")
    p.add_argument("--expected-rows",type=int)
    p.add_argument("--mode",choices=("model","known","heuristic"),required=True)
    p.add_argument("--answerability",choices=("enforce","ignore"),default="enforce")
    p.add_argument("--parents",type=int,default=32)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    a=p.parse_args()
    if bool(a.weights)!=(a.mode=="model") or (a.fixture and not(a.fixture_sha and a.expected_rows)):
        p.error("checkpoint/fixture seal incompatible with selected arm")
    run(a)

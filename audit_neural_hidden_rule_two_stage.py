"""Matched two-stage neural projection audit; exact rule union is offline only."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter, process_time
from types import SimpleNamespace

from audit_neural_hidden_rule_atoms import assess_atoms


class IndependentReference:
    def __init__(self, version_outputs):
        self.predict=version_outputs

    def classification(self,demos,query):
        values=tuple(sorted(set(self.predict(demos,query))))
        if any(type(x) is not int or not -7<=x<=7 for x in values):
            raise ValueError("exact union reference outside registered output range")
        state="determined" if len(values)==1 else "ambiguous" if values else "contradiction"
        return SimpleNamespace(status=state,answer=values[0] if len(values)==1 else None,possible=values)


def check_support(d):
    raw=d["support_answers"]
    if (not isinstance(raw,(list,tuple)) or len(raw)>15 or
        any(type(x) is not int or not -7<=x<=7 for x in raw) or len(set(raw))!=len(raw)):
        raise ValueError("invalid two-stage support classes")
    return set(raw)


def assess_two_stage(rows,scorer,reference,*,mode):
    if mode not in ("all","identity"):
        raise ValueError("invalid runtime hypothesis family")
    live=[]
    def record(public, *, k):
        x=scorer(public,mode=mode)
        if not isinstance(x,dict) or not isinstance(x.get("diagnostics"),dict):
            raise ValueError("missing neural outer-law receipt")
        d=x["diagnostics"]
        if x["candidates"] or d.get("full_program_expansions")!=0:
            raise ValueError("forbidden full-program expansion")
        live.append((public,x))
        return x

    out=assess_atoms(rows,record,reference=reference)
    counters=Counter()
    timing=Counter()
    per_layout={}
    aggregate_work=Counter()
    for (q,pred),detail in zip(live,out["details"],strict=True):
        d=pred["diagnostics"]
        s=check_support(d)
        if pred["answer"] is not None and s!={pred["answer"]}:
            raise ValueError("prediction not uniquely represented by support")
        exact=set(reference.classification(q["demos"],q["query"]).possible)
        actual=d["outer_layouts"]
        if (not isinstance(actual,(list,tuple)) or any(not isinstance(x,str) for x in actual)
                or len(set(actual))!=len(actual) or len(actual)!=(4 if mode=="all" else 1)):
            raise ValueError("outer layout inventory differs from audited arm")
        forwards=d["model_forward_calls_per_batch"]
        if type(forwards) is not int or not 1<=forwards<=2:
            raise ValueError("invalid model-forward receipt")
        counters.update(rows=1,native_outer_layouts=len(actual),model_forwards=forwards,
                        exact_union=s==exact,contains_exact_union=exact<=s,
                        missing=len(exact-s),extra=len(s-exact),empty=not s,singleton=len(s)==1)
        work={}
        for key,v in d.items():
            # Common counters and lightweight backend work remain untouched.
            if type(v) is int and v>=0 and ("checks" in key or "entries" in key or
                    "points" in key or "expansions" in key or "readouts" in key):
                work[key]=v
        aggregate_work.update(work)
        details_layout=d.get("outer_layout_factors",{})
        if isinstance(details_layout,dict):
            for name,r in details_layout.items():
                if isinstance(r,dict):
                    per_layout.setdefault(name,Counter()).update({
                        k:int(v) for k,v in r.items() if type(v) in (int,bool) and v>=0})
        cpu=d.get("model_forward_cpu_seconds")
        if cpu is not None:
            if type(cpu) not in (int,float) or not isfinite(cpu) or not 0<=cpu<=detail["predict_cpu_seconds"]:
                raise ValueError("invalid neural-forward CPU timing")
            timing.update(forward_cpu_episodes=1,model_forward_cpu_seconds=cpu)
        detail.update(outer_layouts=list(actual),model_forward_cpu_seconds=cpu,
                      projected_support=sorted(s),offline_exact_union=sorted(exact),work=work,
                      layout_diagnostics=details_layout)
    out["projection_support_diagnostic"]=dict(counters)
    out["per_layout_work"]=per_layout
    out["work_totals"]=dict(aggregate_work)
    out["prediction_timing"].update(timing)
    return out


def run(a):
    start,wall=process_time(),perf_counter()
    blob=a.fixture.read_bytes()
    if len(blob)>1_000_000 or sha256(blob).hexdigest()!=a.fixture_sha:
        raise ValueError("two-stage fixture hash changed")
    data=json.loads(blob)
    rows=data["rows"] if isinstance(data,dict) else data
    if len(rows)!=a.expected_rows:
        raise ValueError("wrong exact sealed two-stage inventory")
    import torch
    from train_neural_hidden_rule_ordinal_atoms import load_model
    from neural_hidden_rule_two_stage import predict
    from vm_hidden_rule_two_stage_reference import version_outputs
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    model,cfg=load_model(a.weights)
    if cfg["seed"]!=a.seed:raise ValueError("wrong weight seed for arm")

    def score(public, *, mode):
        times=[]
        current=[]
        def begin(_,args): current.append((perf_counter(),process_time()))
        def end(_,args,v):
            w,c=current.pop()
            times.append((perf_counter()-w,process_time()-c))
        pre=model.register_forward_pre_hook(begin)
        post=model.register_forward_hook(end)
        try:z=predict(model,[public],enabled_outer=mode)
        finally:pre.remove();post.remove()
        if len(z)!=1 or current or len(times)!=z[0]["diagnostics"]["model_forward_calls_per_batch"]:
            raise ValueError("declared/observed neural invocation counts differ")
        d={**z[0]["diagnostics"],"model_forward_wall_seconds":sum(w for w,_ in times),
           "model_forward_cpu_seconds":sum(c for _,c in times)}
        return {**z[0],"diagnostics":d}

    result=assess_two_stage(rows,score,IndependentReference(version_outputs),mode=a.mode)
    result.update(seed=a.seed,mode=a.mode,config=cfg,fixture_sha256=a.fixture_sha,
                  weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
                  cpu_seconds=process_time()-start,wall_seconds=perf_counter()-wall,
                  methodology="neural-only inference; fixed all-law exact union used for offline scoring only")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    temp=None
    try:
        with NamedTemporaryFile(mode="w",encoding="utf8",dir=a.out.parent,delete=False) as f:
            temp=Path(f.name);json.dump(result,f,allow_nan=False,indent=2);f.write("\n")
            f.flush();os.fsync(f.fileno())
        os.link(temp,a.out)
    finally:
        if temp is not None:temp.unlink(missing_ok=True)
    print(json.dumps({"mode":a.mode,"seed":a.seed,"complete_pairs":result["complete_pairs"],
                      "results":result["results"]}))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True,choices=(37,83))
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--fixture-sha",required=True)
    p.add_argument("--expected-rows",type=int,required=True)
    p.add_argument("--mode",required=True,choices=("all","identity"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    run(p.parse_args())

"""Matched conditional vs unconditional outer projection; exact reference offline."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import os
from tempfile import NamedTemporaryFile
from time import perf_counter,process_time

from audit_neural_hidden_rule_atoms import assess_atoms
from audit_neural_hidden_rule_two_stage import IndependentReference,check_support


def assess_conditional(rows,scorer,reference,*,mode):
    if mode not in ("conditional","unconditional"):
        raise ValueError("unknown evaluator arm")
    emitted=[]
    def audited(q,*,k):
        x=scorer(q,mode=mode)
        d=x["diagnostics"]
        if x["candidates"] or d.get("full_program_expansions")!=0:
            raise ValueError("conditional projection must not enumerate full programs")
        emitted.append((q,x))
        return x
    z=assess_atoms(rows,audited,reference=reference)
    support=Counter()
    work=Counter()
    timings=Counter()
    for (q,p),detail in zip(emitted,z["details"],strict=True):
        d=p["diagnostics"]
        values=check_support(d)
        if p["answer"] is not None and values!={p["answer"]}:
            raise ValueError("neural acceptance not a projected singleton")
        target=set(reference.classification(q["demos"],q["query"]).possible)
        f=d["model_forward_calls_per_batch"]
        if type(f) is not int or f!=2:
            raise ValueError("wrong two-stage model-forward count")
        layouts=d["outer_layouts"]
        if (not isinstance(layouts,(list,tuple)) or any(type(v) is not str for v in layouts) or
                len(set(layouts))!=len(layouts) or len(layouts)!=(7 if mode=="conditional" else 4)):
            raise ValueError("outer-law inventory does not match the frozen comparator")
        support.update(rows=1,model_forwards=f,outer_layouts=len(layouts),exact_union=values==target,
                       contains_exact_union=target<=values,missing=len(target-values),
                       extra=len(values-target),empty=not values,singleton=len(values)==1)
        counters={k:v for k,v in d.items() if type(v) is int and v>=0 and
                  any(word in k for word in ("checks","entries","points","expansions","readouts","evaluations","guards"))}
        work.update(counters)
        cpu=d.get("model_forward_cpu_seconds")
        if cpu is not None:
            if not 0<=cpu<=detail["predict_cpu_seconds"]:
                raise ValueError("neural timing receipt exceeds observed CPU time")
            timings.update(forward_cpu_episodes=1,model_forward_cpu_seconds=cpu)
        detail.update(offline_exact_union=sorted(target),projected_support=sorted(values),
                      work=counters,model_forward_cpu_seconds=cpu,outer_layouts=layouts)
    z["projection_support_diagnostic"]=dict(support)
    z["work_totals"]=dict(work)
    z["prediction_timing"].update(timings)
    return z


def run(a):
    c,w=process_time(),perf_counter()
    raw=a.fixture.read_bytes()
    if len(raw)>1_000_000 or sha256(raw).hexdigest()!=a.fixture_sha:
        raise ValueError("sealed conditional-outer fixture digest changed")
    doc=json.loads(raw);rows=doc["rows"] if isinstance(doc,dict) else doc
    if len(rows)!=a.expected_rows:
        raise ValueError("wrong sealed row count")
    import torch
    from train_neural_hidden_rule_ordinal_atoms import load_model
    from neural_hidden_rule_conditional_outer import predict
    from vm_hidden_rule_conditional_outer_reference import version_outputs
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    model,cfg=load_model(a.weights)
    if cfg["seed"]!=a.seed:
        raise ValueError("wrong checkpoint seed")

    def score(q,*,mode):
        marks=[];counts=[]
        def pre(_,args):marks.append((perf_counter(),process_time()))
        def post(_,args,result):
            w,c=marks.pop()
            counts.append((perf_counter()-w,process_time()-c))
        h=model.register_forward_pre_hook(pre);i=model.register_forward_hook(post)
        try: out=predict(model,[q],mode=mode)
        finally: h.remove();i.remove()
        if len(out)!=1 or marks or len(counts)!=out[0]["diagnostics"]["model_forward_calls_per_batch"]:
            raise ValueError("wrong observed forward count")
        return {**out[0],"diagnostics":{**out[0]["diagnostics"],
                 "model_forward_wall_seconds":sum(x for x,_ in counts),
                 "model_forward_cpu_seconds":sum(x for _,x in counts)}}

    z=assess_conditional(rows,score,IndependentReference(version_outputs),mode=a.mode)
    z.update(seed=a.seed,mode=a.mode,config=cfg,fixture_sha256=a.fixture_sha,
             weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
             wall_seconds=perf_counter()-w,cpu_seconds=process_time()-c,
             methodology="same full conditional grammar offline truth for both neural ablations")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    temp=None
    try:
        with NamedTemporaryFile(mode="w",encoding="utf8",dir=a.out.parent,delete=False) as f:
            temp=Path(f.name);json.dump(z,f,indent=2,allow_nan=False);f.write("\n")
            f.flush();os.fsync(f.fileno())
        os.link(temp,a.out)
    finally:
        if temp is not None:temp.unlink(missing_ok=True)
    print(json.dumps({"seed":a.seed,"mode":a.mode,"complete_pairs":z["complete_pairs"],"results":z["results"]}))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--fixture-sha",required=True)
    p.add_argument("--expected-rows",type=int,required=True)
    p.add_argument("--mode",choices=("conditional","unconditional"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    run(p.parse_args())

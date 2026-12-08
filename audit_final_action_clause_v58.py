"""Paired genuine goal-dependent numeral selection, with true prefix diagnostic only."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_neural_final_action_probe_v55 import tokenize,CALC
from experiment_queue import atomic

PANEL_SHA="9424cd8fa9f9e76e6bebad90cf72b03b0eee313bd3e37549734b0d690967a9b6"


def numbers(txt):
    words,indices,*_=tokenize(txt)
    return [int(words[i]) for i in indices]


def grade(source, scorer, paired):
    counts=defaultdict(Counter);groups=defaultdict(list)
    if not source or len({row["id"] for row in source}) != len(source):
        raise ValueError("missing or duplicate held data")
    predicted=[scorer(dict(prompt=row["prompt"],prefix_value=row["prefix_value"])) for row in source]
    for row,out in zip(source,predicted,strict=True):
        n=numbers(row["prompt"]); p=row["prefix_value"]
        i=row["final_number_index"]; op=row["operation"]; side=row["prefix_is_left"]
        if (not 0<=i<len(n) or p in n or op not in CALC or type(side) is not bool or CALC[op](*(p,n[i]) if side else (n[i],p))!=row["expected"]):
            raise ValueError("inconsistent independently computed reference")
        j=out["final_number_index"]; what=out["operation"]; l=out["prefix_is_left"]
        if not 0<=j<len(n) or type(l) is not bool or what not in CALC:
            raise ValueError("invalid predicted action")
        m=dict(rows=1,pointer_correct=i==j,op_correct=op==what,side_correct=side==l,
               semantically_exact=(i==j and op==what and (side==l or op!="sub")),
               continued_answer_correct=CALC[what](*(p,n[j]) if l else (n[j],p))==row["expected"])
        for s in ("all",f"op:{op}",f"depth:{row['depth']}",f"visible:{len(n)}",f"rank:{'first' if i==0 else 'last' if i==len(n)-1 else 'interior'}"):
            counts[s].update(m)
        if paired:groups[row["pair_id"]].append((row,j,what,m))
    if paired:
        if len(groups)!=20 or any(len(x)!=2 for x in groups.values()):raise ValueError("expected 20 twin goals")
        for a,b in groups.values():
            x,y=a[0],b[0]
            bx,qx=x["prompt"].rsplit(". ",1);by,qy=y["prompt"].rsplit(". ",1)
            if (bx!=by or qx==qy or numbers(qx) or numbers(qy) or numbers(x["prompt"])!=numbers(y["prompt"])
                or any(x[k]!=y[k] for k in ("prefix_value","prefix_is_left","operation","depth"))
                or any(x[k]==y[k] for k in ("expected","final_number_index"))):
                raise ValueError("paired goals must genuinely change only selected physical quantity")
            counts["paired"].update(rows=1,switched_pointer=a[1]!=b[1],switched_operator=a[2]!=b[2],
                both_pointer_correct=a[3]["pointer_correct"] and b[3]["pointer_correct"],
                both_action_correct=a[3]["semantically_exact"] and b[3]["semantically_exact"])
    return counts


def run(a):
    import torch
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.external:
        from vm_final_action_svamp_v55 import cohort
        rows,z=cohort()
        identity={k:v for k,v in z.items() if "sha256" in k}
    else:
        b=a.fixture.read_bytes()
        if sha256(b).hexdigest()!=PANEL_SHA or a.fixture_sha!=PANEL_SHA:raise ValueError("incorrect sealed V58 panel")
        rows=json.loads(b)["items"];identity=dict(fixture_sha256=PANEL_SHA)
    if a.arm=="prior-uniform":
        from train_neural_final_action_balanced_v57 import load_model,score_row
        m,cfg=load_model(a.weights)
        if cfg["arm"]!="uniform":raise ValueError("wrong frozen prior")
        f=lambda row:score_row(m,row)
    else:
        from train_neural_final_action_local_v58 import load_model,score_row
        m,cfg=load_model(a.weights)
        if cfg["arm"]!=a.arm:raise ValueError("wrong V58 arm")
        f=lambda row:score_row(m,row,arm=a.arm)
    if cfg["seed"]!=a.seed:raise ValueError("wrong research seed")
    r=grade(rows,f,not a.external)
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=r,source=identity,arm=a.arm,seed=a.seed,
        weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
        scope="true numeric prefix is supplied; end-to-end answers are not measured"))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("weights","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--fixture",type=Path);p.add_argument("--fixture-sha")
    p.add_argument("--external",action="store_true");p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--arm",choices=("local","global","prior-uniform"),required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    a=p.parse_args()
    if a.external==(a.fixture is not None) or (not a.external and not a.fixture_sha):p.error("choose one frozen cohort")
    run(a)

"""Independent same-body goal twins, with an explicit supplied true prefix."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import math
from time import perf_counter,process_time

from audit_final_action_clause_v58 import grade,numbers,PANEL_SHA
from experiment_queue import atomic

SEAL="82e560aa732da522b13e8dbb6a1bedb51f32dd0c825c0e47fe863acda35327cf"


def paired_stats(rows, predictions, expected):
    pairs=defaultdict(list)
    if len(rows)!=2*expected:raise ValueError("wrong independent paired inventory")
    for r,y in zip(rows,predictions,strict=True):pairs[r["pair_id"]].append((r,y))
    if len(pairs)!=expected or any(len(p)!=2 for p in pairs.values()):raise ValueError("invalid pair group")
    allcounts=Counter()
    for ((a,x),(b,y)) in pairs.values():
        body1,q1=a["prompt"].rsplit(". ",1);body2,q2=b["prompt"].rsplit(". ",1)
        if body1!=body2 or q1==q2 or numbers(q1) or numbers(q2) or a["expected"]==b["expected"] or any(
            a[k]!=b[k] for k in ("prefix_value","prefix_is_left","operation","depth")):
            raise ValueError("paired raw goal or reference was altered")
        i,j=a["final_number_index"],b["final_number_index"]
        if i==j:raise ValueError("target pointer does not change")
        n=len(numbers(a["prompt"]))
        if n!=len(numbers(b["prompt"])) or not (0<=i<n and 0<=j<n):raise ValueError("invalid physical candidate positions")
        s,t=[z["scores"]["pointer_logits"][:n] for z in (x,y)]
        if not all(math.isfinite(v) for v in s+t):raise ValueError("nonfinite raw pointer logits")
        p,q=x["final_number_index"],y["final_number_index"]
        h=lambda r,z,pos: z["final_number_index"]==pos and z["operation"]==r["operation"] and (z["prefix_is_left"]==r["prefix_is_left"] or r["operation"]!="sub")
        allcounts.update(pairs=1,switched=p!=q,both_pointer_correct=p==i and q==j,
            both_action_correct=h(a,x,i) and h(b,y,j),
            own_pointer_outranks_twin=sum((s[i]>s[j],t[j]>t[i])),
            both_own_outrank_twin=s[i]>s[j] and t[j]>t[i],
            both_at_margin_1=s[i]-s[j]>=1. and t[j]-t[i]>=1.)
    return allcounts


def run(a):
    import torch
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    prior=False;paired=0
    if a.cohort in ("fresh","prior"):
        if a.fixture is None:raise ValueError("missing evaluation source")
        b=a.fixture.read_bytes(); seal=sha256(b).hexdigest()
        expected,pairs=(SEAL,12) if a.cohort=="fresh" else (PANEL_SHA,20)
        if seal!=expected:raise ValueError("wrong sealed panel hash")
        rows=json.loads(b)["items"];paired=pairs
        identity=dict(fixture_sha256=seal)
    else:
        if a.fixture is not None:raise ValueError("external source pinned in adapter")
        from vm_final_action_svamp_v55 import cohort
        rows,scope=cohort();identity={k:v for k,v in scope.items() if "sha256" in k}
    if a.arm=="prior-local":
        from train_neural_final_action_local_v58 import load_model,score_row
        prior=True
    else:
        from train_neural_paired_final_goal_v61 import load_model,score_row
    m,cfg=load_model(a.weights)
    if cfg["arm"]!=("local" if prior else a.arm) or cfg["seed"]!=a.seed:
        raise ValueError("wrong frozen checkpoint")
    preds=[score_row(m,dict(prompt=r["prompt"],prefix_value=r["prefix_value"])) for r in rows]
    keyed={(r["prompt"],r["prefix_value"]):y for r,y in zip(rows,preds,strict=True)}
    if len(keyed)!=len(rows):raise ValueError("duplicate held raw episodes")
    out=dict(rows=grade(rows,lambda r:keyed[r["prompt"],r["prefix_value"]],False))
    if paired:
        if a.cohort=="fresh":
            from audit_fixed_word_overlap_v60 import score as lexical
            out["fixed_lexical_pointer_only"]=lexical(rows,True)
        out["twins"]=paired_stats(rows,preds,paired)
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=out,source=identity,arm=a.arm,seed=a.seed,
        weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),cpu_seconds=process_time()-c,
        wall_seconds=perf_counter()-w,scope="gold intermediate scalar supplied; candidate/operation predicted; no final answer in the network"))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("weights","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--fixture",type=Path);p.add_argument("--cohort",choices=("fresh","prior","external"),required=True)
    p.add_argument("--arm",choices=("active","detached","prior-local"),required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True);p.add_argument("--threads",type=int,choices=(1,),default=1)
    run(p.parse_args())

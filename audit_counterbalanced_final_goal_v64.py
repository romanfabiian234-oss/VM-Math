"""Evaluate balanced synonym/operation schedule on held crossed domain×operation goals."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_paired_final_goal_v61 import paired_stats,SEAL as V61_SEAL
from audit_final_action_clause_v58 import grade,PANEL_SHA
from audit_fixed_word_overlap_v60 import score as lexical
from experiment_queue import atomic

SEAL="5a4d0faefb889151fc2ef10e5ebde684db65f86c94015a3b119f79117f3a9392"


def run(a):
    import torch
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.cohort=="external":
        from vm_final_action_svamp_v55 import cohort
        rows,scope=cohort(); identity={k:v for k,v in scope.items() if "sha256" in k}; n=0
    else:
        seal,n={"fresh":(SEAL,12),"paraphrase":(V61_SEAL,12),"prior":(PANEL_SHA,20)}[a.cohort]
        b=a.fixture.read_bytes()
        if sha256(b).hexdigest()!=seal:raise ValueError("wrong crossed holdout")
        rows=json.loads(b)["items"];identity=dict(fixture_sha256=seal)
    if a.variant=="v64":
        from train_neural_counterbalanced_goal_v64 import load_model,score_row
    else:
        from train_neural_paired_final_goal_v61 import load_model,score_row
    m,cfg=load_model(a.weights)
    if cfg["arm"]!=a.arm or cfg["seed"]!=a.seed:raise ValueError("wrong matched arm/seed")
    preds=[score_row(m,dict(prompt=r['prompt'],prefix_value=r['prefix_value'])) for r in rows]
    by={(r['prompt'],r['prefix_value']):z for r,z in zip(rows,preds,strict=True)}
    if len(by)!=len(rows):raise ValueError("duplicate held prompt")
    f=lambda raw:by[raw['prompt'],raw['prefix_value']]
    result=dict(rows=grade(rows,f,False))
    if n:result['twins']=paired_stats(rows,preds,n)
    if a.cohort=="fresh":
        scope=Counter((r['family'],r['operation']) for r in rows)
        all_families={r['family'] for r in rows}
        if len(all_families)!=4 or len(scope)!=12 or set(scope.values())!={2}:
            raise ValueError("fresh operation/domain crossing not present")
        groups={}
        for (fam,op) in sorted(scope):
            ix=[j for j,r in enumerate(rows) if r['family']==fam and r['operation']==op]
            groups[f'{fam}:{op}']=paired_stats([rows[j] for j in ix],[preds[j] for j in ix],1)
        result['crossed_clusters']=groups
        result['lexical_pointer_only']=lexical(rows,True)
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=result,source=identity,arm=a.arm,seed=a.seed,variant=a.variant,
        weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
        scope="fixed true-prefix diagnostic; never uses family, gold targets or final answer as neural input"))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("weights","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--fixture",type=Path);p.add_argument("--cohort",choices=("fresh","prior","paraphrase","external"),required=True)
    p.add_argument("--arm",choices=("active","detached"),required=True)
    p.add_argument("--variant",choices=("v64","v61"),required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True);p.add_argument("--threads",type=int,choices=(1,),default=1)
    run(p.parse_args())

"""Measure learned lexical cue gate under matched clean/misleading goal questions."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter,process_time

from audit_final_action_clause_v58 import grade,numbers,PANEL_SHA
from audit_fixed_word_overlap_v60 import score as lexical
from audit_paired_final_goal_v61 import paired_stats,SEAL as V61_SEAL
from experiment_queue import atomic

NEW_SEAL="01e867f9318eb64c07e8618479e45dbe7a36746ed5999decfcdd621fc47745af"


def traps(rows,prediction):
    if len(rows)!=24:raise ValueError("incorrect trap scope")
    groups=defaultdict(list)
    for r,p in zip(rows,prediction,strict=True):groups[r['pair_id']].append((r,p))
    if len(groups)!=12 or any(len(v)!=2 for v in groups.values()):raise ValueError("invalid clean/trap pairing")
    c=Counter()
    for pair in groups.values():
        (u,x),(v,y)=sorted(pair,key=lambda a:a[0]['lexical_trap'])
        if u["lexical_trap"] is not False or v["lexical_trap"] is not True:
            raise ValueError("need true matched trap control")
        p,q=u["prompt"],v["prompt"];body=os.path.commonprefix([p,q]).rsplit(". ",1)[0]
        if not body or not p.startswith(body+". ") or not q.startswith(body+". "):
            raise ValueError("raw pair needs a shared body")
        if numbers(p)!=numbers(q) or numbers(p[len(body)+2:]) or numbers(q[len(body)+2:]):
            raise ValueError("the raw target cannot add digits")
        if any(u[k]!=v[k] for k in ('prefix_value','prefix_is_left','operation','depth')) or any(u[k]==v[k] for k in ('expected','final_number_index')):
            raise ValueError("trap pair is not a genuine goal switch")
        a=x['final_number_index']==u['final_number_index'];b=y['final_number_index']==v['final_number_index']
        c.update(pairs=1,both_pointer_correct=a and b,switched_pointer=x['final_number_index']!=y['final_number_index'],
                 chose_clean_target_again_in_trap=y['final_number_index']==u['final_number_index'])
    return c


def run(a):
    import torch
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.cohort=="external":
        from vm_final_action_svamp_v55 import cohort
        rows,scope=cohort(); identity={k:v for k,v in scope.items() if "sha256" in k}
    else:
        digest={"fresh":NEW_SEAL,"paraphrase":V61_SEAL,"prior":PANEL_SHA}[a.cohort]
        data=a.fixture.read_bytes()
        if sha256(data).hexdigest()!=digest:raise ValueError("incorrect frozen evaluation input")
        rows=json.loads(data)['items'];identity=dict(fixture_sha256=digest)
    if a.arm=="prior-local":
        from train_neural_final_action_local_v58 import load_model,score_row
        expected="local"
    else:
        from train_neural_lexical_calibrated_goal_v62 import load_model,score_row
        expected=a.arm
    m,cfg=load_model(a.weights)
    if cfg["arm"]!=expected or cfg["seed"]!=a.seed:
        raise ValueError("unexpected experiment")
    preds=[score_row(m,dict(prompt=r['prompt'],prefix_value=r['prefix_value'])) for r in rows]
    keyed={(r['prompt'],r['prefix_value']):p for r,p in zip(rows,preds,strict=True)}
    if len(keyed)!=len(rows):raise ValueError("duplicate raw held scope")
    f=lambda r:keyed[r['prompt'],r['prefix_value']]
    out=dict(rows=grade(rows,f,False))
    if a.cohort=="fresh":
        out['twins']=traps(rows,preds)
        for a0,k in ((False,'clean'),(True,'trap')):
            x=[r for r in rows if r['lexical_trap'] is a0]
            out[k]=grade(x,f,False)['all']
            out[k+'_fixed_lexical_pointer_only']=lexical(x,False)
    elif a.cohort in ('paraphrase','prior'):
        out['twins']=paired_stats(rows,preds,12 if a.cohort=='paraphrase' else 20)
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=out,source=identity,arm=a.arm,seed=a.seed,
        weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
        scope="true prefix diagnostic, no gold trap labels or raw source metadata passed into model"))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--fixture',type=Path);p.add_argument('--cohort',choices=('fresh','prior','paraphrase','external'),required=True)
    p.add_argument('--arm',choices=('active','detached','prior-local'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True);p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())

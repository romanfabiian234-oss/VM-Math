"""Frozen held event-role transfer; only the text and true prefix enter the model."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_final_action_clause_v58 import grade,PANEL_SHA
from audit_paired_final_goal_v61 import paired_stats,SEAL as V61_SEAL
from experiment_queue import atomic


def run(a):
    import torch
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    from train_neural_event_decision_roles_v73 import load_model,score_row

    if a.cohort=='external':
        from vm_final_action_svamp_v55 import cohort
        rows,q=cohort();tags={k:v for k,v in q.items() if 'sha256' in k};pairs=0
    else:
        data=a.fixture.read_bytes();h=sha256(data).hexdigest()
        if h!=a.fixture_sha:raise ValueError('unexpected V73 frozen panel')
        rows=json.loads(data)['items']
        if a.cohort=='fresh':
            pairs=len(rows)//2
            if pairs<12 or pairs>16 or len(rows)!=pairs*2:raise ValueError('unexpected eligible new panel size')
        elif a.cohort=='prior':assert h==PANEL_SHA;pairs=20
        else:assert h==V61_SEAL;pairs=12
        tags={'fixture_sha256':h}
    model,cfg=load_model(a.weights)
    if cfg['arm']!=a.arm or cfg['seed']!=a.seed:raise ValueError('different frozen V73 arm')
    all_predictions=[score_row(model,dict(prompt=r['prompt'],prefix_value=r['prefix_value'])) for r in rows]
    idx={(q['prompt'],q['prefix_value']):o for q,o in zip(rows,all_predictions,strict=True)}
    if len(idx)!=len(rows):raise ValueError('duplicate physical evaluation inputs')
    f=lambda q:idx[q['prompt'],q['prefix_value']]
    result=dict(rows=grade(rows,f,False))
    if pairs:result['twins']=paired_stats(rows,all_predictions,pairs)
    if a.cohort=='fresh':
        by=defaultdict(list)
        for r in rows:
            if not isinstance(r.get('goal_role'),str):raise ValueError('missing audit-only goal role')
            by[r['goal_role']].append(r)
        for role,group in by.items():result['role:'+role]=grade(group,f,False)['all']
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=result,scope=tags,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
        seed=a.seed,arm=a.arm,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
        methodology='true prefix intentionally supplied, no role labels or physical targets enter raw model input'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--fixture',type=Path);p.add_argument('--fixture-sha')
    p.add_argument('--cohort',choices=('fresh','external','prior','paraphrase'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True);p.add_argument('--arm',choices=('active','detached'),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    a=p.parse_args()
    if a.cohort!='external' and (a.fixture is None or a.fixture_sha is None):p.error('supply pinned panel')
    run(a)

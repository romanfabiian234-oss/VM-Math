"""Independent V76 role/query verification: true prefix diagnostic and no role metadata in inputs."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_final_action_clause_v58 import grade
from audit_paired_final_goal_v61 import paired_stats
from experiment_queue import atomic

SEALS={'fresh':'bf8af46bd2d37bccc0ec9c22bef4c5b95379920f7b98283dad56d96e292738ba',
       'prior':'095d18022010a18c25840aa7459b0d7ae98ae6b7045a4ba4540304ff0ae7c82c',
       'paraphrase':'82e560aa732da522b13e8dbb6a1bedb51f32dd0c825c0e47fe863acda35327cf'}


def run(a):
    import torch
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.variant=='v76':
        from train_neural_query_bound_event_roles_v76 import load_model,score_row
    else:
        from train_neural_event_decision_roles_v73 import load_model,score_row
    if a.cohort=='external':
        from vm_final_action_svamp_v55 import cohort
        rows,q=cohort();scope={k:v for k,v in q.items() if 'sha256' in k}
    else:
        data=a.fixture.read_bytes();seal=sha256(data).hexdigest()
        if seal!=SEALS[a.cohort]:raise ValueError('different frozen held panel')
        rows=json.loads(data)['items'];scope=dict(fixture_sha256=seal)
    model,cfg=load_model(a.weights)
    if cfg['arm']!=a.arm or cfg['seed']!=a.seed:raise ValueError('wrong frozen research arm')
    p=[score_row(model,dict(prompt=r['prompt'],prefix_value=r['prefix_value'])) for r in rows]
    index={(r['prompt'],r['prefix_value']):q for r,q in zip(rows,p,strict=True)}
    if len(index)!=len(rows):raise ValueError('duplicate held raw inputs')
    f=lambda r:index[r['prompt'],r['prefix_value']]
    out=dict(rows=grade(rows,f,False))
    if a.cohort!='external':out['twins']=paired_stats(rows,p,12)
    if a.cohort=='prior':
        k=[i for i,r in enumerate(rows) if r['pair_id']!='v73-10']
        out['without_ambiguous_v73_10']=paired_stats([rows[j] for j in k],[p[j] for j in k],11)
    if a.cohort in ('fresh','prior'):
        grouping=defaultdict(list);goal=defaultdict(Counter);mirror=defaultdict(list)
        for r,pr in zip(rows,p,strict=True):
            name=r['goal_role'];grouping[name].append(r)
            if a.variant!='v76':continue
            d=pr['scores']['goal_role_logits']
            if len(d)!=3:raise ValueError('wrong goal role geometry')
            proposed=max(range(3),key=lambda j:d[j])
            goal[name].update(rows=1,accepted=proposed==0,rejected=proposed==1,planned=proposed==2,
                accepted_vs_hypothetical_correct=(proposed==0)==(name=='actual'))
            mirror[r['pair_id']].append(proposed)
        for name,group in grouping.items():out['role:'+name]=grade(group,f,False)['all']
        out['separate_goal_head_diagnostics']={**goal,'goal_class_changes_between_twins':sum(x[0]!=x[1] for x in mirror.values())}
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=out,source=scope,variant=a.variant,seed=a.seed,arm=a.arm,
        weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
        methodology='True prefix supplied equally. Goal diagnostic counts accepted versus non-accepted, does not rekey historical alternatives. No gold status is a model input.'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--fixture',type=Path);p.add_argument('--cohort',choices=('fresh','prior','paraphrase','external'),required=True)
    p.add_argument('--variant',choices=('v73','v76'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True);p.add_argument('--arm',choices=('active','detached'),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())

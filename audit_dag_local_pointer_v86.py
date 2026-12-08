"""Independent raw-input paired grounding assay for scratch V86 controls."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

from audit_grounded_dag_v79 import plan,tree,numbers,exact_reference,execute_neural
from audit_grounded_dag_scope_v79 import cohort
from experiment_queue import atomic


def action(x):
    op,l,r=x
    return (op,*sorted((l,r))) if op in ('add','mul') else x


def run(a, model_api=None):
    import torch
    if model_api is None:
        from train_neural_dag_local_pointer_v86 import load_model, score_row
    else:
        load_model, score_row = model_api
    from vm_math_neural_demo import DIGIT,DIGIT_SHA
    from vm_neural_grounded_pipeline import load_executor
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.cohort=='official':
        rows,src=cohort()
        if len(rows)!=72:raise ValueError('official verified cohort changed')
    else:
        b=a.fixture.read_bytes()
        if sha256(b).hexdigest()!=a.fixture_sha:raise ValueError('unsealed authored cohort')
        rows=json.loads(b)['items'];src={'fixture_sha256':a.fixture_sha}
        if len(rows)!=24:raise ValueError('expected 24 blind cases')
    m,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed or cfg['arm']!=a.arm:raise ValueError('wrong model')
    net=load_executor(DIGIT,expected_sha256=DIGIT_SHA)
    stats=defaultdict(Counter);pairs=defaultdict(list)
    with torch.inference_mode():
        preds=[score_row(m,dict(prompt=r['prompt'])) for r in rows]
        for row,pred in zip(rows,preds,strict=True):
            digits=numbers(row['prompt'])
            if not 2<=len(digits)<=16 or any(not 0<=n<=127 for n in digits):raise ValueError('bad raw domain')
            g=plan(row['path'],len(digits));p=plan(pred.get('path',pred.get('plan')),len(digits))
            if g is None or tree(g) is None or exact_reference(g,digits)!=row['trace'] or row['answer']!=row['trace'][-1]:
                raise ValueError('bad authored program')
            answer,calls,trace=execute_neural(p,digits,net);oracle,_,_=execute_neural(g,digits,net)
            first=bool(p) and action(g[0])==action(p[0])
            same=tree(p)==tree(g)
            report=dict(rows=1,valid=int(p is not None),depth_correct=int(p is not None and len(p)==len(g)),
                        first_action_correct=int(first),correct_program=int(same),answer_correct=int(answer==row['answer']),
                        known_program_neural_correct=int(oracle==row['answer']),neural_calls=calls,complete_trace_correct=int(trace==row['trace']))
            for key in ('all','depth:'+str(len(g))):stats[key].update(report)
            if a.cohort=='fresh':
                pid=row.get('pair_id',row.get('pair_key',row.get('pair')))
                if not isinstance(pid,str):raise ValueError('paired metadata missing')
                pairs[pid].append((digits,g,p,answer,row['answer'],report))
    if pairs:
        if len(pairs)!=12 or any(len(v)!=2 for v in pairs.values()):raise ValueError('wrong blind pair design')
        for u,v in pairs.values():
            if u[0]!=v[0] or u[4]==v[4]:raise ValueError('pair must keep numerals/order and change target')
            gold_changed=[i for i,(x,y) in enumerate(zip(u[1],v[1],strict=True)) if action(x)!=action(y)]
            if not gold_changed:raise ValueError('reference plans identical')
            paths=u[2],v[2]
            if all(paths) and all(len(x)>max(gold_changed) for x in paths):
                asteps,bsteps=([action(x[i]) for i in gold_changed] for x in paths)
                both_change=asteps!=bsteps
                correct_switch=all([action(r[2][i]) for i in gold_changed]==[action(r[1][i]) for i in gold_changed] for r in (u,v))
            else:
                both_change=correct_switch=False
            stats['pairs'].update(dict(pairs=1,both_answers_correct=int(all(x[5]['answer_correct'] for x in (u,v))),
                both_programs_correct=int(all(x[5]['correct_program'] for x in (u,v))),changed_at_affected_step=int(both_change),
                correct_at_all_affected_steps_both=int(correct_switch),affected_steps=len(gold_changed)))
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=stats,source=src,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
      weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),executor_sha256=DIGIT_SHA,arm=a.arm,seed=a.seed,
      scope='All planner outputs generated from raw text before scoring; reference plans and exact arithmetic used only by the offline checker.'))
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out','fixture'):p.add_argument('--'+k,type=Path,required=(k!='fixture'))
    p.add_argument('--fixture-sha');p.add_argument('--cohort',choices=('fresh','official'),required=True)
    p.add_argument('--arm',choices=('active','control'),required=True);p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())

"""Measure candidate coverage, not deployable accuracy, for frozen V84 planners."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from heapq import nsmallest
from itertools import product
import json
from pathlib import Path
from time import perf_counter, process_time

from audit_grounded_dag_v79 import plan, tree, OPS as NORMALIZE
from audit_grounded_wide_v84 import scope
from audit_grounded_dag_scope_v79 import cohort as narrow
from experiment_queue import atomic

WIDTHS = (1, 4, 16, 64)


def proposals(actions, stop, width):
    """Pure bounded beam: no numbers or labels. Do not prune dead partials."""
    beam = [(0.0, ())]
    done = []
    for t, (options, log_stop) in enumerate(zip(actions, stop, strict=True)):
        # A width-W beam cannot use any locally lower-ranked >W option.
        ranked = nsmallest(width, ((-p, a) for p, a in options))
        beam = nsmallest(width, ((cost+rank, prefix+(a,)) for (cost,prefix), (rank,a) in product(beam,ranked)))
        if t >= 1:
            done.extend((cost-log_stop[1], p) for cost,p in beam)
        beam = [(cost-log_stop[0],p) for cost,p in beam]
    connected_plans = [(cost, t) for cost,p in done if (t := tree(p)) is not None]
    unique = {}
    for cost,k in sorted(connected_plans):
        unique.setdefault(k, cost)
    return list(unique)[:width]


def run(a):
    import torch
    from neural_grounded_dag_v79 import collate, choose, OPS, MAX_STEPS
    from train_neural_dag_wider_v84 import load_model
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    model,cfg=load_model(a.weights)
    if cfg['arm']!=a.arm or cfg['seed']!=a.seed:raise ValueError('unexpected checkpoint')
    if a.cohort=='wide':
        rows,proof=scope()
    elif a.cohort=='narrow':
        rows,proof=narrow()
    else:
        b=a.fixture.read_bytes()
        if sha256(b).hexdigest()!=a.fixture_sha:raise ValueError('test fixture changed')
        rows=json.loads(b)['items'];proof={'fixture_sha256':a.fixture_sha}
    total=Counter()
    with torch.inference_mode():
        for row in rows:
            data=collate([row['prompt']]);count=int(data['num_mask'][0].sum())
            pred=choose(model(**data,dynamic=True),num_count=count)
            logits=model(**data,dynamic=False)
            mask=logits['candidate_mask'][0]
            raw=mask.shape[1]-MAX_STEPS
            def ref(i):return ('raw',i) if i<raw else ('step',i-raw)
            ll,rr,oo,ss=(logits[key+'_logits'][0].log_softmax(-1).tolist() for key in ('left','right','operator','stop'))
            rows_by_step=[]
            for t in range(MAX_STEPS):
                ids=mask[t].nonzero().flatten().tolist()
                rows_by_step.append([(ll[t][i]+rr[t][j]+oo[t][k],(NORMALIZE[op],ref(i),ref(j)))
                    for i,j,(k,op) in product(ids,ids,enumerate(OPS))])
            frozen={k:proposals(rows_by_step,ss,k) for k in WIDTHS}
            gold=plan(row['path'],count);key=tree(gold)
            if key is None:raise ValueError('malformed reference')
            total['rows']+=1
            total['ordinary_exact']+=tree(plan(pred['plan'],count))==key
            for k,values in frozen.items():
                total[f'beam{k}_top1_exact']+=bool(values) and values[0]==key
                total[f'beam{k}_contains_exact']+=key in values
                total[f'beam{k}_candidates']+=len(values)
            # Offline attribution only: these ranks never influence a beam.
            for t,(op,l,r) in enumerate(gold):
                idx=lambda x:x[1] if x[0]=='raw' else raw+x[1]
                total['actions']+=1
                for name,v,g in [('left',ll[t],idx(l)),('right',rr[t],idx(r)),('op',oo[t],[NORMALIZE[x] for x in OPS].index(op))]:
                    at=sorted(range(len(v)), key=lambda i:(-v[i],i)).index(g)+1
                    total[name+'_rank1']+=at<=1;total[name+'_rank4']+=at<=4
                total['true_stop_rank1']+=ss[t][int(t==len(gold)-1)]==max(ss[t])
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=total,source=proof,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
      weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),arm=a.arm,seed=a.seed,
      scope='Frozen candidate search with 4 steps versus greedy STOP; candidate coverage uses reference only after proposals. No answer execution.'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out','fixture'):p.add_argument('--'+k,type=Path,required=k!='fixture')
    p.add_argument('--fixture-sha');p.add_argument('--cohort',choices=('synthetic','wide','narrow'),required=True)
    p.add_argument('--arm',choices=('narrow','wide'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())

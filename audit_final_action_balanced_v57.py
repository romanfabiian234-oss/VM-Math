"""Evaluate new sampler with fixed neural weights and explicit true-prefix diagnostic."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_neural_final_action_probe_v55 import score,tokenize
from experiment_queue import atomic


def run(a):
    import torch
    from train_neural_final_action_balanced_v57 import load_model
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    model,cfg=load_model(a.weights)
    if any(cfg[k]!=v for k,v in [('arm',a.arm),('seed',a.seed)]):
        raise ValueError('incorrect V57 arm')
    if a.external:
        from vm_final_action_svamp_v55 import cohort
        rows,source=cohort()
        receipt={k:v for k,v in source.items() if 'sha256' in k}
        label='prior official SVAMP strict diagnostics'
        groups={}
    else:
        b=a.fixture.read_bytes()
        if sha256(b).hexdigest()!=a.fixture_sha:
            raise ValueError('incorrect frozen V57 panel')
        rows=json.loads(b)['items']
        def pos(r):
            n=len(tokenize(r['prompt'])[1]);j=r['final_number_index']
            if n<3 or not 0<=j<n:raise ValueError('physical rank cannot support three bands')
            return 'first' if j==0 else 'last' if j==n-1 else 'interior'
        freq=Counter(pos(r) for r in rows)
        if len(rows)!=24 or set(freq)!={'first','interior','last'} or min(freq.values())!=8:
            raise ValueError('new rank balance changed')
        if sorted(Counter(r['operation'] for r in rows).values()) != [8,8,8]:
            raise ValueError('new operation balance changed')
        receipt=dict(fixture_sha256=a.fixture_sha)
        label='new original rank-balanced diagnostic; no blind data in fitting'
        groups={x:score([r for r in rows if pos(r)==x],model,'full')['all'] for x in freq}
    r=dict(score(rows,model,'full'))
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=r,position_groups=groups,source=receipt,arm=a.arm,seed=a.seed,
       weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,scope=label))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--fixture',type=Path);p.add_argument('--fixture-sha')
    p.add_argument('--external',action='store_true')
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    p.add_argument('--arm',choices=('uniform','balanced'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    a=p.parse_args()
    if a.external==(a.fixture is not None) or (not a.external and not a.fixture_sha):
        p.error('use exactly one pinned evaluation input')
    run(a)

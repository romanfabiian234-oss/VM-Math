"""Held evaluation of the oracle-prefix final-action diagnostic, not a solver."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
import operator
from pathlib import Path
from time import perf_counter,process_time

from experiment_queue import atomic
from neural_transfer_story import tokenize

CALC=dict(add=operator.add,sub=operator.sub,mul=operator.mul)


def score(rows, model, arm):
    from train_neural_final_action_probe_v55 import score_row

    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('missing or duplicate held rows')
    counts=defaultdict(Counter)
    # Run predictions on only the public task and deliberately supplied true prefix.
    predicted=[score_row(model,dict(prompt=r['prompt'],prefix_value=r['prefix_value']),arm=arm) for r in rows]
    for row,out in zip(rows,predicted,strict=True):
        words,positions,*_=tokenize(row['prompt'])
        nums=[int(words[p]) for p in positions]
        p=row['prefix_value']; true_index=row['final_number_index']; true_op=row['operation']
        true_left=row['prefix_is_left']; gold=row['expected']; depth=row['depth']
        if true_op not in CALC or type(true_left) is not bool or p in nums or not 0<=true_index<len(nums):
            raise ValueError('invalid held gold provenance')
        def compute(i,op,left):
            operands=(p,nums[i]) if left else (nums[i],p)
            return CALC[op](*operands)
        if compute(true_index,true_op,true_left)!=gold:
            raise ValueError('held reference fails exact replay')
        pred_i=out['final_number_index'];pred_op=out['operation'];pred_left=out['prefix_is_left']
        ptr,op,side=pred_i==true_index,pred_op==true_op,pred_left==true_left
        metrics=dict(rows=1,pointer_correct=ptr,op_correct=op,side_correct=side,
            exact=ptr and op and side,semantically_exact=ptr and op and (side or true_op!='sub'),
            continued_answer_correct=compute(pred_i,pred_op,pred_left)==gold,
            last_visible_pointer_correct=true_index==len(nums)-1,baseline_majority_op_correct=true_op=='sub',
            baseline_joint_correct=true_index==len(nums)-1 and true_op=='sub' and not true_left)
        for group in ('all',f'op:{true_op}',f'depth:{depth}',f'visible:{len(nums)}'):
            counts[group].update(metrics)
    return counts


def run(a):
    import torch
    from train_neural_final_action_probe_v55 import load_model

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.external:
        from vm_final_action_svamp_v55 import holdout_rows
        rows=holdout_rows()
        cohort_type='strict released SVAMP, ephemeral'
        fixture_sha=None
    else:
        data=a.fixture.read_bytes()
        fixture_sha=sha256(data).hexdigest()
        if fixture_sha!=a.fixture_sha:
            raise ValueError('incorrect held fixture')
        rows=json.loads(data)['items']
        if len(rows)!=24:
            raise ValueError('incorrect held size')
        cohort_type='24 independently authored diagnostic tasks'
    model,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed or cfg['arm']!=a.arm:
        raise ValueError('different experimental checkpoint')
    counts=score(rows,model,a.arm)
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=counts,arm=a.arm,seed=a.seed,
        fixture_sha256=fixture_sha,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
        scope=cohort_type,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
        methodology='True prefix value given equally to every arm; final answer computed only offline from predicted action. Majority baseline predicts last number, subtraction, prefix on right. Not end-to-end math.'))


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    for key in ('fixture','weights','out'):
        ap.add_argument('--'+key,type=Path,required=key != 'fixture')
    ap.add_argument('--fixture-sha')
    ap.add_argument('--external',action='store_true')
    ap.add_argument('--arm',choices=('full','no-question','no-text'),required=True)
    ap.add_argument('--seed',type=int,choices=(37,83),required=True)
    ap.add_argument("--threads",type=int,choices=(1,),default=1)
    a=ap.parse_args()
    if a.external == (a.fixture is not None) or (not a.external and not a.fixture_sha):
        ap.error('supply one pinned fixture or the pinned external adapter')
    run(a)

"""Held verification of the learned authentic operand-pair planner."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter,process_time

from audit_feasible_depth_v39 import legal_cap
from audit_authentic_operand_locality_v38 import physically_grouped
from audit_mixed_depth_v30 import semantically_equal,replay
from experiment_queue import atomic


def run(a):
    import torch
    from neural_mixed_depth_story_v30 import collate,choose_dynamic,OPS
    from train_neural_authentic_pair_op_v41 import load_model
    from vm_neural_grounded_pipeline import load_executor,execute_learned
    from vm_authentic_pair_op_data_v41 import first_plan_matches
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.official_train:
        from audit_gsm8k_official_test_planners import cohort
        rows,scope=cohort(a.official_train,a.official_test)
        if len(rows)!=26:raise ValueError('wrong strict official cohort')
        scope['kind']='pinned_strict_official_gsm8k_test_only'
        fixture_sha=scope['fingerprint']
    else:
        raw=a.fixture.read_bytes()
        if sha256(raw).hexdigest()!=a.fixture_sha:raise ValueError('unsealed held panel')
        rows=json.loads(raw)['rows']
        if not 36<=len(rows)<=40 or len({r['id'] for r in rows})!=len(rows):raise ValueError('wrong held sample')
        scope={'kind':'prior_original_fixed_two_step' if a.prior else 'independent_original_cross_sentence_fixed_two_step'}
        fixture_sha=a.fixture_sha
    if any(len(row['plan'])!=5 for row in rows):raise ValueError('expected two actual operations')
    model,cfg=load_model(a.weights)
    if a.seed!=cfg['seed']:raise ValueError('unexpected weights seed')
    executor=load_executor(a.executor,expected_sha256=a.executor_sha)
    counts=defaultdict(Counter)
    elapsed=0.
    with torch.inference_mode():
        for row in rows:
            text=row['text']
            numbers=list(map(int,re.findall(r'[0-9]+',text)))
            x=collate([text]);n=int(x['num_mask'].sum())
            if n!=len(numbers) or n not in (3,4,5):raise ValueError('wrong visible inventory')
            # Use the same structural scope check in both matched arms.
            # It supplies no operand identities, operation choices or answers.
            h=model.depth.register_forward_hook(lambda _, args, result:legal_cap(result,n))
            t=perf_counter()
            try:out=model(**x,dynamic=True)
            finally:h.remove()
            got=choose_dynamic(out,num_count=n)
            plan=got['plan'];pred=execute_learned(executor,numbers,plan)
            elapsed+=perf_counter()-t
            gold=row['plan'];ans=row['answer'];first=gold[:3]
            if replay(gold,numbers)[-1]!=ans or len(set(gold[::2]))!=3:
                raise ValueError('held reference changed')
            i,op,j=first
            pair=out['operand_pair_operator_logits'][0]
            known=pair[i,j]
            if op!='-':
                known=(known+pair[j,i])*.5
            known_op=OPS[int(known.argmax())]
            payload=dict(rows=1,available=plan is not None,
                first_plan_match=bool(plan and first_plan_matches(plan[:3],
                    {'first_plan_targets':[first] if op=='-' else [first,[j,op,i]]})),
                exact_operation_on_known_pair=known_op==op,
                reversed_subtraction=bool(plan and op=='-' and plan[:3]==[j,'-',i]),
                first_operator_correct=bool(plan and plan[1]==op),
                exact_depth=got['predicted_depth']==2,full_plan_equivalent=semantically_equal(plan,gold),
                neural_correct=pred['status']=='ok' and pred['answer']==ans,
                actual_steps=got['actual_steps'])
            if a.prior or a.official_train:
                spans=[m.span() for m in re.finditer(r'[0-9]+',text)]
                cross=physically_grouped(text,spans,i,j)['cross_or_question']
            else:
                cross=row.get('first_operands_cross_sentence')
                if type(cross) is not bool:
                    raise ValueError('unverified physical cross-sentence receipt')
            for k in ('total','cross_sentence' if cross else 'same_sentence',
                      'op:'+op):
                counts[k].update(payload)
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=counts,scope=scope,
       weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),fixture_sha256=fixture_sha,
       raw_pipeline_elapsed_seconds=elapsed,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
       methodology='genuine raw neural answer before gold; known pair and equivalence only diagnostic; arithmetic uses frozen learned executor without exact fallback'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','executor','out'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('fixture','official-train','official-test'):p.add_argument('--'+k,type=Path)
    p.add_argument('--fixture-sha')
    p.add_argument('--executor-sha',required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--prior',action='store_true')
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    a=p.parse_args()
    if (bool(a.official_train)!=bool(a.official_test) or bool(a.fixture)!=bool(a.fixture_sha) or
        bool(a.official_train)==bool(a.fixture) or (a.prior and not a.fixture)):
        p.error('use a sealed original panel or the two pinned official splits')
    run(a)

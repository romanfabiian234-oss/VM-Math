"""Held raw/prior reference-type transfer, no oracle programs at inference."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import process_time,perf_counter

from audit_grounded_dag_scope_v79 import cohort
from audit_grounded_dag_v79 import FRESH_SHA,plan,connected,tree,numbers,exact_reference,execute_neural
from experiment_queue import atomic


def run(a):
    import torch
    from vm_math_neural_demo import DIGIT,DIGIT_SHA
    from vm_neural_grounded_pipeline import load_executor
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.variant=='v82':
        from train_neural_typed_grounded_dag_v82 import load_model,score_row
    else:
        from train_neural_grounded_dag_v79 import load_model,score_row
    if a.cohort=='official':rows,proof=cohort()
    else:
        raw=a.fixture.read_bytes();seal=sha256(raw).hexdigest()
        if seal!=(FRESH_SHA if a.cohort=='prior' else a.fixture_sha):raise ValueError('held scope hash changed')
        rows=json.loads(raw)['items'];proof=dict(fixture_sha256=seal)
    model,cfg=load_model(a.weights)
    if cfg['arm']!=a.arm or cfg['seed']!=a.seed:raise ValueError('wrong fixed model')
    net=load_executor(DIGIT,expected_sha256=DIGIT_SHA)
    totals=defaultdict(Counter); paired=defaultdict(list); status=Counter()
    with torch.inference_mode():
        guesses=[score_row(model,dict(prompt=r['prompt'])) for r in rows]
        for r,g in zip(rows,guesses,strict=True):
            visible=numbers(r['prompt'])
            gold=plan(r['path'],len(visible))
            if gold is None or not connected(gold) or exact_reference(gold,visible)!=r['trace']:raise ValueError('incorrect held reference')
            chosen=plan(g.get('path',g.get('plan')),len(visible))
            ans,steps,tr=execute_neural(chosen,visible,net)
            o,_,_=execute_neural(gold,visible,net)
            status[g.get('reason','unspecified')]+=1
            truth=[(j,left[0],right[0]) for j,(_,left,right) in enumerate(gold)]
            tails=truth[1:]
            source_correct=source_total=prior_correct=prior_total=both_prior_covered=0
            for j,left,right in tails:
                prior_total+=sum(k=='step' for k in (left,right))
                source_total+=2
                if chosen is not None and j<len(chosen):
                    ae,be=chosen[j][1][0],chosen[j][2][0]
                    source_correct+=sum((ae==left,be==right))
                    prior_correct+=sum(p==t=='step' for p,t in zip((ae,be),(left,right)))
                    both_prior_covered+=left==right==ae==be=='step'
            summary=dict(rows=1,plan_valid=chosen is not None,correct_depth=chosen is not None and len(chosen)==len(gold),
                correct_program=tree(chosen)==tree(gold),learned_answer_correct=ans==r['answer'],
                known_program_neural_correct=o==r['answer'],neural_calls=steps,
                aligned_authored_tail_source_total=source_total,aligned_authored_tail_source_correct=source_correct,
                aligned_authored_prior_total=prior_total,aligned_authored_prior_correct=prior_correct,
                aligned_authored_both_prior_correct=both_prior_covered,aligned_authored_both_prior_total=sum(l==r=='step' for _,l,r in tails))
            for subset in ('all',f'depth:{len(gold)}','uses_2_prior_join' if any(l==r=='step' for _,l,r in tails) else 'no_2_prior_join'):
                totals[subset].update(summary)
            if a.cohort=='fresh':paired[r['pair_id']].append((r,visible,summary))
    if a.cohort=='fresh':
        if len(paired)<8 or any(len(v)!=2 for v in paired.values()):raise ValueError('paired scope integrity')
        for q in paired.values():
            l,r=q
            if l[1]!=r[1] or l[0]['answer']==r[0]['answer'] or l[0]['prompt']==r[0]['prompt']:
                raise ValueError('invalid held typed reference goal twin')
            for x in ('learned_answer_correct','correct_program','plan_valid'):
                totals['twins']['both_'+x]+=int(l[2][x] and r[2][x])
            totals['twins']['pairs']+=1
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=totals,refusal_or_selection_reason=status,source=proof,seed=a.seed,arm=a.arm,
      weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),executor_sha256=DIGIT_SHA,
      cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
      methodology='Full learned raw path and arithmetic. Tail type scoring aligns by authored step index, not graph reorder equivalence; canonical program scoring is separate.'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--fixture',type=Path);p.add_argument('--fixture-sha')
    p.add_argument('--cohort',choices=('fresh','prior','official'),required=True);p.add_argument('--variant',choices=('v79','v82'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True);p.add_argument('--arm',choices=('active','detached','conditioned'),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    a=p.parse_args()
    run(a)

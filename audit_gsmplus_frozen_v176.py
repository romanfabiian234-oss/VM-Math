"""No fitting. Score frozen V79 on two sealed GSM-Plus perturbation families."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

from audit_gsmplus_scope_v174 import MINIMUM, PLUS_SHA, census, physical, read
from audit_gsmplus_scope_v175 import FULL_SHA
from audit_grounded_dag_v79 import connected, execute_neural, exact_reference, plan, tree
from experiment_queue import atomic, read as receipt

def h_model(path):
    return sha256(path.read_bytes()).hexdigest()

def main(a):
    import torch
    from train_neural_grounded_dag_v79 import load_model, score_row
    from vm_math_neural_demo import DIGIT, DIGIT_SHA
    from vm_neural_grounded_pipeline import load_executor

    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    seeds={r['seed_question'] for r in read(a.mini,PLUS_SHA,2400)}
    pairs={}
    scope=census(a.source,FULL_SHA,10552,seeds,pair_sink=pairs)
    if not scope['evaluate_eligible']: raise ValueError('source eligibility not met')
    pairs={f:tuple((b,c) for _,_,b,c in rr if all(n['op']!='/' for n in b['path'])) for f,rr in pairs.items()}
    counts={f:len(rr) for f,rr in pairs.items()}
    if min(counts.values())<MINIMUM:
        atomic(a.out,dict(eligible=False,counts=counts));return
    root=Path('../vm-math-neural-state')/f'grounded-dag-v79-fit-{a.arm}-{a.seed}'
    if getattr(a,'fit_receipt',None):
        root=a.fit_receipt.parent
        result=receipt(a.fit_receipt)
        if result['config']['variant']!=a.variant or result['config']['seed']!=a.seed:
            raise ValueError('V178 fit contract mismatch')
        assert h_model(root/'weights.npz')==result['weights_sha']
        a.weight_sha=result['weights_sha']
    w=root/'weights.npz'
    check=sha256(w.read_bytes()).hexdigest()
    if a.weight_sha!=check: raise ValueError('frozen weight digest mismatch')
    model,cfg=load_model(w)
    if cfg['arm']!=a.arm or cfg['seed']!=a.seed: raise ValueError('frozen weight contract')
    executor=load_executor(DIGIT,expected_sha256=DIGIT_SHA)
    out={}
    with torch.inference_mode():
        for family, rr in pairs.items():
            c=Counter()
            pred=[(score_row(model,dict(prompt=b['prompt'])),score_row(model,dict(prompt=x['prompt']))) for b,x in rr]
            for (b,x),pp in zip(rr,pred,strict=True):
                scores=[]
                for side,r,z in zip(('original','perturbed'),(b,x),pp,strict=True):
                    nums=physical(r)
                    guess=plan(z.get('path',z.get('program')) if isinstance(z,dict) else z,len(nums))
                    gold=plan(r['path'],len(nums))
                    if not connected(gold) or exact_reference(gold,nums)!=r['trace']: raise ValueError('reference mismatch')
                    got,_,_=execute_neural(guess,nums,executor)
                    oracle,_,_=execute_neural(gold,nums,executor)
                    value=got==r['answer']; exact=tree(guess)==tree(gold)
                    scores.append((value,exact,got))
                    c[f'{side}_answer']+=value;c[f'{side}_plan']+=exact;c[f'{side}_oracle_answer']+=oracle==r['answer']
                c['both_correct_answers']+=scores[0][0] and scores[1][0]
                c['both_correct_plans']+=scores[0][1] and scores[1][1]
                c['same_nonempty_prediction']+=scores[0][2] is not None and scores[0][2]==scores[1][2]
            out[family]=dict(c)
    atomic(a.out,dict(eligible=True,counts=counts,out=out,arm=a.arm,seed=a.seed,
                      weight_sha=check,executor_sha=DIGIT_SHA,source_commit=scope['source_commit'],variant=getattr(a,'variant',None)))

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--source',type=Path,required=True);p.add_argument('--mini',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,required=True,choices=(1,));p.add_argument('--arm',required=True,choices=('neutral','conditioned'))
    p.add_argument('--seed',type=int,required=True,choices=(37,83));p.add_argument('--weight-sha');p.add_argument('--fit-receipt',type=Path);p.add_argument('--variant',choices=('control','changed'))
    main(p.parse_args())

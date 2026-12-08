"""Matched frozen neural decoders: greedy, joint pointers, and pair-conditioned op."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter,process_time

from audit_feasible_depth_v39 import legal_cap
from audit_mixed_depth_v30 import replay,semantically_equal
from experiment_queue import atomic
from vm_authentic_pair_op_data_v41 import first_plan_matches


def run(a):
    import torch
    from neural_mixed_depth_story_v30 import collate
    from train_neural_authentic_pair_op_v41 import load_model
    from vm_authentic_joint_decode_v42 import decode
    from vm_neural_grounded_pipeline import load_executor,execute_learned
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    blob=a.fixture.read_bytes()
    if sha256(blob).hexdigest()!=a.fixture_sha:raise ValueError('held seal differs')
    rows=json.loads(blob)['rows']
    if not 36<=len(rows)<=40 or len({r['id'] for r in rows})!=len(rows):raise ValueError('wrong inventory')
    model,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed:raise ValueError('weights seed mismatch')
    executor=load_executor(a.executor,expected_sha256=a.executor_sha)
    stats=defaultdict(Counter); latencies=defaultdict(list); rows0=[]
    orderings=['greedy','joint','pair']
    with torch.inference_mode():
        for rowno,r in enumerate(rows):
            text=r['text'];digits=list(map(int,re.findall(r'[0-9]+',text)))
            b=collate([text]);n=int(b['num_mask'].sum())
            if not 3<=n<=5 or n!=len(digits):raise ValueError('unexpected physical inventory')
            h=model.depth.register_forward_hook(lambda _, args, out:legal_cap(out,n))
            try:raw=model(**b,dynamic=True)
            finally:h.remove()
            metrics={}
            # A rotating order avoids always giving one decoder a warm cache.
            rotate=rowno%3; output={}
            for arm in orderings[rotate:]+orderings[:rotate]:
                start=perf_counter()
                d=decode(raw,n,mode=arm)
                plan=d.get('plan')
                output[arm]=(d,plan,execute_learned(executor,digits,plan))
                latencies[arm].append(perf_counter()-start)
            # Only now may the evaluator inspect gold. No answer reranking.
            gold=r['plan']; answer=r['answer']
            if len(gold)!=5 or not all(0<=x<=127 for x in replay(gold,digits)) or replay(gold,digits)[-1]!=answer:
                raise ValueError('independent plan validation failed')
            i,op,j=gold[:3]; targets=[[i,op,j]] if op=='-' else [[i,op,j],[j,op,i]]
            for arm,(payload,plan,result) in output.items():
                values=dict(rows=1,has_plan=plan is not None,
                    first_exact=bool(plan and first_plan_matches(plan[:3],{'first_plan_targets':targets})),
                    exact_plan=plan==gold,equivalent_plan=semantically_equal(plan,gold),
                    neural_correct=result['status']=='ok' and result['answer']==answer)
                cands=payload.get('candidates') or []
                if cands:
                    sequences=[x['plan'] if isinstance(x,dict) else x for x in cands]
                    if not all(isinstance(x,(tuple,list)) and len(x)==5 for x in sequences):
                        raise ValueError('bad ranked candidate shape')
                    for k in (5,10,25):
                        values[f'gold_in_top{k}']=any(semantically_equal(p,gold) for p in sequences[:k])
                for key in (arm,f'{arm}:has_foil' if n>3 else f'{arm}:three_values',f'{arm}:first_{op}'):
                    stats[key].update(values)
                metrics[arm]=values
            rows0.append(dict(id=r['id'],metrics=metrics))
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=stats,details=rows0,scope='independent original fixed-two-step tasks',
       fixture_sha256=a.fixture_sha,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
       decoder_and_neural_executor_seconds={k:sum(v) for k,v in latencies.items()},
       cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
       methodology='single shared raw forward; same learned executor; ranked by learned logits with no use of label, values, or exact arithmetic; oracle rank reported only after output'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','executor','fixture','out'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('executor-sha','fixture-sha'):p.add_argument('--'+k,required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())

"""Evaluate learned operand-pair selection with raw and fixed-depth scopes separate."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from time import process_time,perf_counter

from audit_feasible_depth_v39 import legal_cap
from audit_mixed_depth_v30 import replay,semantically_equal
from experiment_queue import atomic


def run(a):
    import torch
    from neural_mixed_depth_story_v30 import collate
    from neural_authentic_pair_rank_v43 import decode_ranked
    from train_neural_authentic_pair_rank_v43 import load_model
    from vm_neural_grounded_pipeline import load_executor,execute_learned
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    data=a.fixture.read_bytes()
    if sha256(data).hexdigest()!=a.fixture_sha:raise ValueError('held seal differs')
    rows=json.loads(data)['rows']
    if not 36<=len(rows)<=40 or len({r['id'] for r in rows})!=len(rows):
        raise ValueError('wrong panel inventory')
    model,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed:raise ValueError('weight seed differs')
    exec0=load_executor(a.executor,expected_sha256=a.executor_sha)
    counts=defaultdict(Counter); detail=[]
    with torch.inference_mode():
        for row in rows:
            digits=list(map(int,re.findall(r'[0-9]+',row['text'])))
            b=collate([row['text']]); n=int(b['num_mask'].sum())
            if not 3<=n<=5 or n!=len(digits):raise ValueError('unsupported digit scope')
            variants={}
            for mode in ('raw_validity_only','fixed_depth_diagnostic'):
                def mask(_,args,z):
                    return legal_cap(z,n if mode=='raw_validity_only' else 3)
                h=model.depth.register_forward_hook(mask)
                try:out=model(**b,dynamic=True)
                finally:h.remove()
                for name,neutral in (('ranked',False),('neutral',True)):
                    trial=decode_ranked(out,n,neutral_rank=neutral)
                    plan=trial['plan']
                    ans=execute_learned(exec0,digits,plan)
                    variants[(mode,name)]=(trial,ans)
            # No gold, exact arithmetic, or false-pair annotations affect any prediction.
            gold=row['plan']; answer=row['answer']; i,op,j=gold[:3]
            if len(gold)!=5 or replay(gold,digits)[-1]!=answer or any(not 0<=v<=127 for v in replay(gold,digits)):
                raise ValueError('bad gold')
            allowed={(i,j)} if op=='-' else {(i,j),(j,i)}
            aliases={tuple(pair) for pair in row.get('coincidental_first_pairs',[])}
            if aliases&allowed or any(not 0<=x<n or not 0<=y<n or x==y for x,y in aliases):
                raise ValueError('invalid numerical coincidence inventory')
            detail_row={'id':row['id']}
            for (mode,name),(trial,pred) in variants.items():
                p=trial['plan']
                first_pair=(p[0],p[2]) if p else None
                winning=first_pair in allowed
                ranks=trial.get('candidates',[])
                ranked_first_pairs=list(dict.fromkeys((x['plan'][0],x['plan'][2]) for x in ranks))
                d=dict(rows=1,has_plan=p is not None,exact_ordered_pair=winning,
                       first_op=bool(p and p[1]==op),exact_first_step=winning and p[1]==op,
                       exact_plan_equivalent=semantically_equal(p,gold),
                       accidental_pair=first_pair in aliases,
                       member_swap_subtraction=bool(op=='-' and first_pair==(j,i)),
                       neural_correct=pred['status']=='ok' and pred['answer']==answer,
                       pair_in_top3=any(v in allowed for v in ranked_first_pairs[:3]))
                key=f'{mode}:{name}'
                for sub in ('total','foil' if n>3 else 'three_visible','op'+op):
                    counts[f'{key}:{sub}'].update(d)
                detail_row[key]=d
            detail.append(detail_row)
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=counts,details=detail,fixture_sha256=a.fixture_sha,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
       cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,scope='original independent task set',
       methodology='learned outputs only; fixed two-step arm is an offline domain diagnostic; no exact arithmetic or gold used to rank, known collisions only scored afterward'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','executor','fixture','out'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('executor-sha','fixture-sha'):p.add_argument('--'+k,required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())

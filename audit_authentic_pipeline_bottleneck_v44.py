"""Offline error decomposition for the frozen two-step pair-ranking planner."""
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


def run(a):
    import torch
    from neural_mixed_depth_story_v30 import collate
    from neural_authentic_pair_rank_v43 import decode_ranked
    from train_neural_authentic_pair_rank_v43 import load_model
    from vm_neural_grounded_pipeline import load_executor,execute_learned
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    d=a.fixture.read_bytes()
    if sha256(d).hexdigest()!=a.fixture_sha:raise ValueError('wrong frozen panel')
    rows=json.loads(d)['rows']
    if len(rows)!=36 or len({v['id'] for v in rows})!=36:raise ValueError('invalid original panel')
    net,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed:raise ValueError('weights seed differs')
    exec0=load_executor(a.executor,expected_sha256=a.executor_sha)
    result=defaultdict(Counter)
    with torch.inference_mode():
        for row in rows:
            text=row['text'];digits=list(map(int,re.findall(r'[0-9]+',text)))
            x=collate([text]);n=int(x['num_mask'].sum())
            if n!=len(digits) or not 3<=n<=5:raise ValueError('wrong physical inventory')
            h=net.depth.register_forward_hook(lambda _, args, out:legal_cap(out,3))
            try:raw=net(**x,dynamic=True)
            finally:h.remove()
            ranked=decode_ranked(raw,n)
            chosen=ranked['plan']; baseline=execute_learned(exec0,digits,chosen)
            # Offline interventions start only after the unassisted choice.
            gold=row['plan'];target=row['answer'];initial,op1,b,op2,last=gold
            if replay(gold,digits)[-1]!=target:raise ValueError('bad gold replay')
            allowed={(initial,b)} if op1=='-' else {(initial,b),(b,initial)}
            cand=[r['plan'] for r in ranked.get('candidates',[]) if (r['plan'][0],r['plan'][2]) in allowed]
            if not cand:raise ValueError('frozen decoder must enumerate valid ground pair')
            best=cand[0]; exact=list(gold); exact[3]=best[3]
            modes={'baseline_fixed2':(chosen,baseline),
                   'known_first_pair':(best,execute_learned(exec0,digits,best)),
                   'known_first_action':([best[0],op1,best[2],best[3],best[4]],None),
                   'known_pointers_and_first_op':(exact,None),
                   'known_entire_plan':(gold,None)}
            for mode,(plan,pred) in modes.items():
                if pred is None:pred=execute_learned(exec0,digits,plan)
                metrics=dict(rows=1,correct=pred['status']=='ok' and pred['answer']==target,
                     equivalent=semantically_equal(plan,gold),first_operator=plan[1]==op1,
                     second_operator=plan[3]==op2,second_pointer=plan[4]==last,
                     refused=pred['status']!='ok')
                for part in ('total','foil' if n>3 else 'three_visible','second_op'+op2):
                    result[f'{mode}:{part}'].update(metrics)
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=result,scope='independent original fixed-two-step diagnosis',
       fixture_sha256=a.fixture_sha,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
       cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
       methodology='baseline plan and answer committed before reading gold; later interventions only diagnose facts missing from raw prediction; no retraining and no deployment'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','executor','fixture','out'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('executor-sha','fixture-sha'):p.add_argument('--'+k,required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())

"""Raw text -> learned plan -> frozen neural arithmetic, no exact fallback."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import resource
from statistics import median
from time import perf_counter,process_time

from audit_three_step_story_v26 import canonical,replay
from audit_gsm8k_two_step_planner import structural,replay as replay_two
from experiment_queue import atomic


def expected_trace(plan,digits):
    if len(plan)==5:return list(replay_two(plan,digits))
    return replay(plan,digits)


def canonical_any(plan):
    return structural(plan) if len(plan)==5 else canonical(plan)


def summary_timing(values):
    if not values:return dict(count=0)
    x=sorted(values)
    return dict(count=len(x),median_s=median(x),p95_s=x[max(0,(95*len(x)+99)//100-1)],total_s=sum(x))


def run(a):
    import torch
    from vm_neural_grounded_pipeline import load_executor,execute_learned
    from neural_gsm8k_two_step_planner import collate,choose as choose_two
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.version in (30,33,34,35,37,48):
        if a.version==48:
            from train_neural_augmented_foil_plan_v48 import load_model
        elif a.version==37:
            from train_neural_temporal_event_op_v37 import load_model
        elif a.version==35:
            from train_neural_temporal_equivariance_v35 import load_model
        elif a.version==34:
            from train_neural_temporal_precedence_v34 import load_model
        elif a.version==33:
            from train_neural_temporal_anchor_v33 import load_model
        else:
            from train_neural_mixed_depth_v30 import load_model
        from neural_mixed_depth_story_v30 import choose_dynamic as pick
    elif a.version==24:
        from train_neural_gsm8k_aux_v24 import load_model
        pick=choose_two
    else:
        from neural_three_step_story_recurrent import choose as pick
        if a.version==26:
            from train_neural_three_step_story_v26 import load_model
        else:
            from train_neural_three_step_aux_v27 import load_model
    if a.fixture:
        raw=a.fixture.read_bytes()
        if sha256(raw).hexdigest()!=a.fixture_sha:raise ValueError('invalid sealed panel')
        pack=json.loads(raw);rows=pack['rows'] if isinstance(pack,dict) else pack
        scope={'eligible':len(rows),'fixture_sha256':a.fixture_sha,'type':'pinned_asdiv_strict_external' if a.aggregate_only else 'independent_original'}
    else:
        from audit_gsm8k_official_test_planners import cohort
        rows,scope=cohort(a.train_source,a.test_source)
        scope['type']='pinned_strict_official_test_subset'
    planner,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed:raise ValueError('planner seed does not match the run')
    executor=load_executor(a.executor,expected_sha256=a.executor_sha)
    plan_time=[];execute_time=[];known_time=[]
    counts=defaultdict(Counter);errors=Counter();details=[]
    with torch.inference_mode():
        for r in rows:
            raw_text=r['text'];digits=list(map(int,re.findall(r'[0-9]+',raw_text)))
            s=perf_counter()
            batch=collate([raw_text],arm=cfg.get('model_arm','ordered'))
            if int(batch['num_mask'].sum())!=len(digits):raise ValueError('raw physical inventory disagrees')
            logits=planner(**batch,dynamic=True) if a.version in (30,33,34,35,37,48) else planner(**batch)
            out=pick(logits,num_count=len(digits))
            plan=out['plan'];plan_time.append(perf_counter()-s)
            s=perf_counter()
            neural=execute_learned(executor,digits,plan)
            execute_time.append(perf_counter()-s)
            # The predicted neural answer above is already final. Gold and exact
            # calculations below are evaluators, never candidates or fallbacks.
            gold=r['plan'];reference=expected_trace(gold,digits)
            if reference[-1]!=r['answer']:raise ValueError('fixture arithmetic differs')
            s=perf_counter()
            known=execute_learned(executor,digits,gold);known_time.append(perf_counter()-s)
            exact_predicted=expected_trace(plan,digits) if plan else []
            answer=neural['answer'];known_answer=known['answer']
            payload=dict(rows=1,neural_answered=neural['status']=='ok',
               neural_correct=neural['status']=='ok' and answer==r['answer'],
               planner_equivalent=bool(plan and canonical_any(plan)==canonical_any(gold)),
               offline_from_predicted_correct=bool(exact_predicted and exact_predicted[-1]==r['answer']),
               executor_exact_if_returned=bool(neural['status']=='ok' and exact_predicted and answer==exact_predicted[-1]),
               executor_trace_exact=bool(neural['status']=='ok' and neural['intermediates']==exact_predicted),
               known_plan_neural_answered=known['status']=='ok',
               known_plan_neural_correct=known['status']=='ok' and known_answer==r['answer'],
               known_plan_trace_exact=known['status']=='ok' and known['intermediates']==reference)
            if a.version in (30,33,34,35,37,48):
                payload['depth_correct']=out['predicted_depth']==len(reference)
                payload['recurrent_calls']=out['actual_steps']
                payload['recurrent_calls_static']=3
            for k in ('total','contains_multiply' if '*' in gold[1::2] else 'no_multiply'):
                counts[k].update(payload)
            if neural['status']!='ok':errors[neural['reason']]+=1
            if a.fixture and not a.aggregate_only:details.append(dict(id=r['id'],predicted=plan,neural_answer=answer,
                learned_steps=neural['learned_steps'],math_status=neural['status'],**payload))
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=counts,scope=scope,refusals=errors,details=details,seed=a.seed,arm=cfg['arm'],version=a.version,
           timing=dict(raw_planner=summary_timing(plan_time),generated_plan_executor=summary_timing(execute_time),
                       oracle_plan_executor=summary_timing(known_time),
                       raw_to_neural_answer=summary_timing([x+y for x,y in zip(plan_time,execute_time,strict=True)])),
           weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),executor_sha256=a.executor_sha,
           cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
           peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
           methodology='all accepted answers from learned digit execution of the raw-only planner; no exact fallback; known-plan arm is an offline diagnostic only'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--version',type=int,choices=(24,26,27,30,33,34,35,37,48),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--executor',type=Path,required=True)
    p.add_argument('--executor-sha',required=True)
    p.add_argument('--fixture',type=Path)
    p.add_argument('--fixture-sha')
    p.add_argument('--aggregate-only',action='store_true')
    p.add_argument('--train-source',type=Path)
    p.add_argument('--test-source',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    a=p.parse_args()
    if bool(a.fixture)!=bool(a.fixture_sha) or bool(a.fixture)==bool(a.train_source and a.test_source):
        p.error('use either sealed independent fixture or both pinned GSM8K source splits')
    run(a)

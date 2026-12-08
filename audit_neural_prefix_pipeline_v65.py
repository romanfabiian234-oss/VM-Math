"""Frozen neural text→first action→learned scalar→learned final action diagnostic."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_final_action_clause_v58 import numbers,CALC
from experiment_queue import atomic

OP={"+":0,"-":1,"*":2,"add":0,"sub":1,"mul":2}


def calc_one(neural,op,a,b):
    from audit_neural_plan_execution import calc
    if type(a) is not int or type(b) is not int or not 0<=a<=127 or not 0<=b<=127:
        return None
    y=calc(neural,OP[op],a,b,wide=True)
    return int(y) if y is not None and y.denominator==1 else None


def complete(model,scorer,prompt,visible,prefix,first_used=None):
    if prefix is None or not 0<=prefix<=127:
        return None,None,None
    pred=scorer(model,dict(prompt=prompt,prefix_value=prefix))
    i=pred['final_number_index']
    if i not in range(len(visible)):raise ValueError("invalid physical pointer")
    if first_used is not None:
        eligible=[i for i in range(len(visible)) if i not in first_used]
        v=pred['scores']['pointer_logits']
        if not eligible: return None,None,None
        i=max(eligible,key=lambda j:v[j])
    l,r=(prefix,visible[i]) if pred['prefix_is_left'] else (visible[i],prefix)
    return i,pred['operation'],(l,r)


def run(a):
    import torch
    from audit_feasible_depth_v39 import legal_cap
    from neural_cross_sentence_attention_v49 import collate,choose_at_depth,choose_dynamic
    from train_neural_cross_sentence_attention_v49 import load_model as load_first
    from audit_svamp_two_step_scope_v50 import cohort
    from vm_final_action_svamp_v55 import _convert,holdout_rows
    from vm_math_neural_demo import DIGIT,DIGIT_SHA
    from vm_neural_grounded_pipeline import load_executor,execute_learned

    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    original,scope=cohort(); retained={row["id"]:row for row in holdout_rows()}
    if len(retained)!=89:raise ValueError("unexpected strict SVAMP evaluation scope")
    if a.final_version=="58": from train_neural_final_action_local_v58 import load_model,score_row
    elif a.final_version=="61": from train_neural_paired_final_goal_v61 import load_model,score_row
    elif a.final_version=="62": from train_neural_lexical_calibrated_goal_v62 import load_model,score_row
    elif a.final_version=="73": from train_neural_event_decision_roles_v73 import load_model,score_row
    else: raise ValueError("unknown final-action source")
    p,p0=load_first(a.planner); m,m0=load_model(a.final)
    if p0['seed']!=a.seed or m0['seed']!=a.seed or m0['arm']!=a.arm:
        raise ValueError("not the frozen matched arm")
    neural=load_executor(DIGIT,expected_sha256=DIGIT_SHA)
    stats=defaultdict(Counter);timing=Counter()
    with torch.inference_mode():
        for original_row in original:
            target=retained.get(original_row['id'])
            if target is None:continue
            raw=target['prompt']; v=numbers(raw); n=len(v); batch=collate([raw])
            if len(set(v))!=n or n not in (3,4) or int(batch['num_mask'].sum())!=n:
                raise ValueError("physical source geometry not eligible")
            h=p.depth.register_forward_hook(lambda _,b,z:legal_cap(z,n))
            tic=perf_counter()
            try:logits=p(**batch,dynamic=True)
            finally:h.remove()
            timing['shared_planner_seconds']+=perf_counter()-tic
            fixed=choose_at_depth(logits,2,num_count=n)
            original_dyn=choose_dynamic(logits,num_count=n)
            for key,plan in (("original_dynamic",original_dyn["plan"]),("original_fixed2",fixed["plan"])):
                t=perf_counter(); out=execute_learned(neural,v,plan); timing[key]+=perf_counter()-t
                stats[key].update(rows=1,completed=out['status']=='ok',answer=out['status']=='ok' and out['answer']==target['expected'])
            trace=fixed['plan']; used=None
            if trace is not None:
                a0,op1,a1=trace[:3]
                t=perf_counter(); prefix=calc_one(neural,op1,v[a0],v[a1]);timing['hybrid_first_calculation']+=perf_counter()-t
                used={a0,a1}
            else:prefix=None
            in_range=prefix is not None and 0<=prefix<=127
            stats['first'].update(rows=1,generated_prefix=in_range,true_prefix=prefix==target['prefix_value'],
               fixed_plan=trace is not None,correct_first_raw=trace is not None and trace[:3]==original_row['plan'][:3])
            for name,known,mask in (('hybrid_unrestricted',prefix,None),('hybrid_distinct',prefix,used),
                                    ('oracle_unrestricted',target['prefix_value'],None)):
                t=perf_counter();i,op,args=complete(m,score_row,raw,v,known,mask)
                out=calc_one(neural,op,*args) if args is not None else None
                timing[name]+=perf_counter()-t
                stats[name].update(rows=1,completed=out is not None,
                    answer=out is not None and out==target['expected'],
                    pointer=i==target['final_number_index'],used_reused=bool(used and i in used))
    if any(v['rows']!=89 for v in stats.values()):raise ValueError("mismatched control denominator")
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=stats,timing_seconds=timing,seed=a.seed,arm=a.arm,version=a.final_version,
        source_hash=scope['source_sha256'],first_weights_sha256=sha256(a.planner.read_bytes()).hexdigest(),
        final_weights_sha256=sha256(a.final.read_bytes()).hexdigest(),executor_sha256=DIGIT_SHA,
        cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
        scope="released strict SVAMP eval-only. Hybrid calculates both stages with learned frozen DigitNet, never exact fallback. Oracle given only in its explicitly named diagnostic."))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ('planner','final','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--final-version',choices=('58','61','62','73'),required=True)
    p.add_argument('--arm',choices=('local','active','detached'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True);p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())

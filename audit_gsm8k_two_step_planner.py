"""Independent broader story program evaluation; arithmetic only scores offline."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
from operator import add,sub,mul
import json
from pathlib import Path
import re
from time import perf_counter,process_time

from experiment_queue import atomic


_OPS={'+':add,'-':sub,'*':mul}


def structural(plan):
    i,x,j,y,k=plan
    def node(op,a,b):
        if op=='-':return op,a,b
        t=[]
        for item in (a,b):
            if item[0]==op:t.extend(item[1:])
            else:t.append(item)
        return (op,*sorted(t))
    return node(y,node(x,('v',i),('v',j)),('v',k))


def replay(plan,nums):
    i,x,j,y,k=plan
    if len({i,j,k})!=3 or not all(type(p) is int and 0<=p<len(nums) for p in (i,j,k)):
        raise ValueError('invalid independent physical pointer')
    t=_OPS[x](nums[i],nums[j])
    return t,_OPS[y](t,nums[k])


def run(a):
    import torch
    from neural_gsm8k_two_step_planner import collate,choose
    if a.version==29:
        from train_neural_gsm8k_value_v29 import load_model
        from neural_gsm8k_value_grounded_v29 import collate
    elif a.version==24:
        from train_neural_gsm8k_aux_v24 import load_model
    elif a.version==23:
        from train_neural_gsm8k_balanced_v23 import load_model
    elif a.version==21:
        from train_neural_gsm8k_operand_v21 import load_model
    elif a.version==20:
        from train_neural_gsm8k_equiv_v20 import load_model
    else:
        from train_neural_gsm8k_two_step_v19 import load_model
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    raw=a.fixture.read_bytes()
    if sha256(raw).hexdigest()!=a.fixture_sha:raise ValueError('unexpected fixture seal')
    d=json.loads(raw);rows=d['rows'] if isinstance(d,dict) else d
    if (len(rows)!=a.expected_rows or len({x['id'] for x in rows})!=a.expected_rows
            or len({x['text'] for x in rows})!=a.expected_rows):
        raise ValueError('unexpected independent cohort')
    model,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed:raise ValueError('wrong matched seed')
    choice=cfg['model_arm']
    flip={'ordered':'scrambled','scrambled':'ordered','actual':'remapped','remapped':'actual'}
    desired=choice if a.form=='matched' else flip[choice]
    counts=defaultdict(Counter);parents=defaultdict(list);details=[]
    with torch.inference_mode():
        for r in rows:
            text=r['text']; nums=list(map(int,re.findall(r'[0-9]+',text)))
            batch=collate([text],arm=desired)
            if int(batch['num_mask'].sum())!=len(nums):raise ValueError('visible numbers disagree with public model')
            logits=model(**batch)
            answer=choose(logits,num_count=len(nums))
            gold=r['plan'];fst,ref=replay(gold,nums)
            if any(structural(candidate)!=structural(gold) or replay(candidate,nums)[1]!=ref
                   for candidate in r.get('equivalent_plans',())):
                raise ValueError('invalid declared plan equivalence')
            if ref!=r['answer'] or not 0<=fst<=127 or not 0<=ref<=127:
                raise ValueError('independent fixture failed exact replay')
            p=answer['plan']
            s,t=replay(p,nums) if p else (None,None)
            correct=p is not None and structural(p)==structural(gold)
            exact=p==gold
            allowed=r.get('equivalent_plans')
            contract=bool(p is not None and (p in allowed if allowed is not None else correct))
            numeric=t==ref
            op_match=bool(p and p[1::2]==gold[1::2])
            first_exact=bool(p and p[:3]==gold[:3])
            first_equivalent=bool(p and p[1]==gold[1] and (first_exact or
                (p[1] in ('+','*') and (p[0],p[2])==(gold[2],gold[0]))))
            if correct and not numeric:raise ValueError('structure canon conflated different expressions')
            f=dict(rows=1,exact_plan=exact,structure_equivalent=correct,
                   exact_first_calculation=first_exact,equivalent_first_calculation=first_equivalent,
                   contract_plan=contract,checked_answer=numeric,
                   answer_only=numeric and not correct,initial_pointer=bool(p and p[0]==gold[0]),
                   physical_set=bool(p and set(p[::2])==set(gold[::2])),
                   ordered_op_pair=op_match,first_operator=bool(p and p[1]==gold[1]),second_operator=bool(p and p[3]==gold[3]),valid_prediction=bool(p and 0<=s<=127 and 0<=t<=127),
                   allocations=answer['combinations_considered'])
            for k in ('total','family:'+r['family'],'op_pair:'+''.join(gold[1::2]),
                      'within31' if max(fst,ref)<=31 else 'above31','cue:'+str(r.get('cue_layout','not_labeled'))):
                counts[k].update(f)
            parents[r['parent']].append((exact,correct,numeric,contract,op_match))
            details.append(dict(id=r['id'],predicted=p,exact_plan=exact,structure_equivalent=correct,contract_plan=contract,checked_answer=numeric))
    if len(parents)!=a.expected_pairs or any(len(x)!=2 for x in parents.values()):
        raise ValueError('unexpected independent pair count')
    for i,k in enumerate(('exact','structure','answer','contract','operators')):
        counts['total']['paired_'+k]=sum(all(row[i] for row in x) for x in parents.values())
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.out.exists():raise FileExistsError(a.out)
    atomic(a.out,dict(results=counts,details=details,seed=a.seed,arm=cfg['arm'],evaluation_form=desired,
               fixture_sha256=a.fixture_sha,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
               cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
               methodology='model commits a distinct-pointer program before reading gold; exact arithmetic only validates completed plans offline'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--version',type=int,choices=(19,20,21,23,24,29),default=19)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--fixture-sha',required=True)
    p.add_argument('--expected-rows',type=int,default=40)
    p.add_argument('--expected-pairs',type=int,default=20)
    p.add_argument('--form',choices=('matched','opposite'),default='matched')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())

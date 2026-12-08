"""Fixed three-step audit with raw-only model inference and exact offline replay."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from operator import add,mul,sub
from pathlib import Path
import re
from time import perf_counter,process_time

from experiment_queue import atomic


OPS={'+':add,'-':sub,'*':mul}


def canonical(plan):
    cur=('v',plan[0])
    for op,index in zip(plan[1::2],plan[2::2],strict=True):
        nxt=('v',index)
        if op=='-':cur=(op,cur,nxt)
        else:
            a=cur[1:] if cur[0]==op else (cur,)
            cur=(op,*sorted((*a,nxt)))
    return cur


def replay(plan,digits):
    idx=plan[::2]
    if len(idx)!=4 or any(type(i) is not int or not 0<=i<len(digits) for i in idx) or len(set(idx))!=4:
        raise ValueError('invalid physical four-source plan')
    cur=digits[idx[0]];values=[]
    for op,i in zip(plan[1::2],idx[1:],strict=True):
        cur=OPS[op](cur,digits[i]);values.append(cur)
    return values


def run(a):
    import torch
    from neural_three_step_story_recurrent import collate,choose
    if a.version==27:
        from train_neural_three_step_aux_v27 import load_model
    else:
        from train_neural_three_step_story_v26 import load_model
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.fixture:
        raw=a.fixture.read_bytes()
        if sha256(raw).hexdigest()!=a.fixture_sha:raise ValueError('wrong fixture seal')
        d=json.loads(raw);rows=d['rows'] if isinstance(d,dict) else d
        if len(rows)!=36:raise ValueError('unexpected independent size')
    else:
        from vm_three_step_story_synthetic import development_rows
        rows=list(development_rows(a.seed+900,parents=54))
        raw=json.dumps(rows,sort_keys=True,separators=(',',':')).encode()
        if len(rows)!=108:raise ValueError('unexpected DEVELOPMENT size')
    if len({r['text'] for r in rows})!=len(rows):raise ValueError('repeated evaluation text')
    model,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed:raise ValueError('wrong matched seed')
    totals=defaultdict(Counter);by_pair=defaultdict(list);details=[]
    with torch.inference_mode():
        for r in rows:
            text=r['text'];digits=list(map(int,re.findall(r'[0-9]+',text)))
            batch=collate([text])
            if int(batch['num_mask'].sum())!=len(digits):raise ValueError('numeric position inventory differs')
            output=choose(model(**batch),num_count=len(digits))
            pred=output['plan'];gold=r['plan']
            known=replay(gold,digits)
            if known[-1]!=r['answer'] or not all(0<=i<=127 for i in known):
                raise ValueError('fixture replay differs')
            trace=replay(pred,digits) if pred else []
            equivalent=bool(pred and canonical(pred)==canonical(gold))
            numeric=bool(trace and trace[-1]==known[-1])
            if equivalent and not numeric:raise ValueError('canonicalization lost semantics')
            fields=dict(rows=1,exact_plan=pred==gold,equivalent_plan=equivalent,checked_answer=numeric,
                        answer_only=numeric and not equivalent,
                        first_equivalent=bool(pred and canonical(pred[:3])==canonical(gold[:3])),
                        first_operator=bool(pred and pred[1]==gold[1]),
                        second_operator=bool(pred and pred[3]==gold[3]),
                        third_operator=bool(pred and pred[5]==gold[5]),
                        all_operators=bool(pred and pred[1::2]==gold[1::2]),
                        exact_operand_set=bool(pred and set(pred[::2])==set(gold[::2])),
                        plans_considered=output['combinations_considered'])
            fam=str(r.get('family','unspecified'))
            for k in ('total','family:'+fam,'triple:'+''.join(gold[1::2]),
                      'contains_multiply' if '*' in gold[1::2] else 'no_multiply',
                      'cue:'+str(r.get('cue_layout','not_labeled'))):
                totals[k].update(fields)
            by_pair[r['parent']].append((equivalent,numeric))
            details.append(dict(id=r['id'],predicted=pred,equivalent=equivalent,offline_numeric=numeric))
    if len(by_pair)*2!=len(rows) or any(len(x)!=2 for x in by_pair.values()):
        raise ValueError('invalid complete sibling coverage')
    totals['total']['equivalent_pairs']=sum(all(x[0] for x in pair) for pair in by_pair.values())
    totals['total']['numeric_pairs']=sum(all(x[1] for x in pair) for pair in by_pair.values())
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=totals,details=details,seed=a.seed,arm=cfg['arm'],
           mode='independent' if a.fixture else 'generated_dev',
           fixture_sha256=sha256(raw).hexdigest(),weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
           cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
           methodology='length three explicitly supplied to both matched planners; no learned stop claim, no calculator in forward'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--version',type=int,choices=(26,27),default=26)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--fixture',type=Path)
    p.add_argument('--fixture-sha')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    a=p.parse_args()
    if bool(a.fixture)!=bool(a.fixture_sha):p.error('provide fixture seal')
    run(a)

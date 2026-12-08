"""Compare fixed learned abstention to the same planner without its gate."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter,process_time

from audit_gsm8k_two_step_planner import structural,replay
from experiment_queue import atomic


def run(a):
    import torch
    from neural_gsm8k_grounded_refusal import collate,choose
    from train_neural_gsm8k_refusal_v25 import load_model
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    raw=a.fixture.read_bytes()
    if sha256(raw).hexdigest()!=a.fixture_sha:raise ValueError('fixture digest differs')
    fixture=json.loads(raw);rows=fixture['rows'] if isinstance(fixture,dict) else fixture
    n=40 if a.positive_only else 48
    if len(rows)!=n or len({i['id'] for i in rows})!=n or len({i['text'] for i in rows})!=n:
        raise ValueError('unexpected independent scope')
    model,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed:raise ValueError('wrong matched seed')
    results={k:defaultdict(Counter) for k in ('gated','same_model_ungated')}
    probabilities=[];details=[];paired=defaultdict(list)
    brier=0.
    with torch.inference_mode():
        for row in rows:
            text=row['text'];digits=list(map(int,re.findall(r'[0-9]+',text)))
            batch=collate([text],arm=cfg.get('model_arm','ordered'))
            if int(batch['num_mask'].sum())!=len(digits):raise ValueError('numeric inventory mismatch')
            logits=model(**batch)
            gated=choose(logits,num_count=len(digits),require_answerable=True)
            ungated=choose(logits,num_count=len(digits),require_answerable=False)
            p=gated['answerable_probability'];gold=row['plan'];truth=gold is not None
            if row.get('status',('unique' if truth else 'unknown'))!=('unique' if truth else 'unknown'):
                raise ValueError('ground truth and label disagree')
            if truth:
                tmp,ans=replay(gold,digits)
                if ans!=row['answer'] or not 0<=tmp<=127 or not 0<=ans<=127:
                    raise ValueError('test plan replay disagrees')
            elif row['answer'] is not None:
                raise ValueError('unknown test row has a single answer')
            else:
                witnesses=row.get('witness',())
                out_answers=set()
                if len(witnesses)!=2:raise ValueError('unknown case needs two verified alternatives')
                for case in witnesses:
                    vals,ops=case['values'],case['operations']
                    if (len(vals)!=3 or len(ops)!=2 or not case['assumption']
                            or any(type(v) is not int or not 0<=v<=127 for v in vals)):
                        raise ValueError('invalid possible interpretation')
                    step,answer=replay([0,ops[0],1,ops[1],2],vals)
                    if (step!=case['intermediate'] or answer!=case['answer']
                            or not 0<=step<=127 or not 0<=answer<=127):
                        raise ValueError('interpretation does not replay exactly')
                    out_answers.add(answer)
                if len(out_answers)!=2:raise ValueError('answers do not establish ambiguity')

            probabilities.append((p,truth))
            brier+=(p-int(truth))**2
            paired[row['parent']].append((truth,p,digits,gated['plan'] is not None))
            out=dict(id=row['id'],truth_answerable=truth,probability=p)
            for key,r in (('gated',gated),('same_model_ungated',ungated)):
                pred=r['plan'];took=pred is not None
                good=truth and took and structural(pred)==structural(gold)
                hit=truth and took and replay(pred,digits)[1]==row['answer']
                wa=truth and took and not hit
                c1=dict(rows=1,positive=truth,negative=not truth,attempted=took,
                        true_accept=truth and took,true_reject=not truth and not took,
                        false_accept=not truth and took,false_reject=truth and not took,
                        equivalent_plan=good,offline_numeric=hit,wrong_known_answer=wa,
                        corrected_decision=(truth==took),plans_scored=r['combinations_scored'])
                for k in ('total','family:'+row['family']):
                    results[key][k].update(c1)
                out[key]=dict(answered=took,correct_plan=good,plan=pred)
            details.append(out)
    if not a.positive_only:
        if len(paired)!=24:raise ValueError('expected 24 complete pairs')
        rank=0;correct_pairs=0
        for pair in paired.values():
            if len(pair)!=2 or sum(x[0] for x in pair)!=1 or pair[0][2]!=pair[1][2]:
                raise ValueError('unexpected same-digit contrast pair')
            x,y=sorted(pair,key=lambda x:not x[0])
            rank+=x[1]>y[1]
            correct_pairs+=x[3] and not y[3]
        results['gated']['total']['pairs_correct']=correct_pairs
        results['gated']['total']['pairs_correct_probability_order']=rank
    elif not all(v for _,v in probabilities):
        raise ValueError('unexpected abstention item on positives-only panel')
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=results,details=details,seed=a.seed,arm=cfg['arm'],
                       brier_loss=brier/n,positive_only=a.positive_only,fixture_sha256=a.fixture_sha,
                       weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
                       cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
                       methodology='locked gate at argmax; raw-only inference, exact plan and answer checked offline'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--fixture-sha',required=True)
    p.add_argument('--positive-only',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())

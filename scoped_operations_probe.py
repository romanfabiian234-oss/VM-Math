"""Glossary revision, scope controls, and uncertainty about novel aliases."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from scoped_operations import OPS,solve


def direct(value,k,op):
    if op=='set':return k
    if op=='add':return value+k
    if op=='subtract':return value-k
    if op=='multiply':return value*k
    return value/k


def panel(seed,mode,n):
    r=random.Random(seed)
    for i in range(n):
        names=r.sample(('Ada','Belle','Chen','Dora','Finn','Greta'),3)
        init={s:Q(r.randint(1,25)) for s in names}
        a,b,c=names
        alias=f'tac{i}{r.randrange(1000)}'
        k=Q(r.randint(2,10))
        k2=Q(r.randint(2,7))
        first,second=r.sample(OPS,2)
        if mode=='current':
            events=(f'From now on, {alias} means {first}.',f'Apply {alias} to {a} with {k}.',
                 f'From now on, {alias} means {second}.',f'Apply {alias} to {a} with {k2}.')
            gold={direct(direct(init[a],k,first),k2,second)}
            stale={direct(direct(init[a],k,first),k2,first)}
        elif mode=='late':
            events=(f'Apply {alias} to {a} with {k}.',f'From now on, {alias} means {second}.',
                 f'Apply {alias} to {a} with {k2}.')
            gold={direct(direct(init[a],k,p),k2,second) for p in OPS}
            stale={direct(direct(init[a],k,second),k2,second)}
        elif mode=='same':
            events=(f'Apply {alias} to {a} with {k}.',f'Apply {alias} to {a} with {k2}.')
            gold={direct(direct(init[a],k,p),k2,p) for p in OPS}
            stale={direct(direct(init[a],k,p),k2,q) for p,q in product(OPS,repeat=2)}
        else:
            events=(f'Apply {alias} to {b} with {k}.',f'Apply other to {c} with {k2}.',
                    f'From now on, final means set.',f'Apply final to {a} with {k}.')
            gold=stale={k}
        yield init,events,a,gold,stale


def run():
    t,cpu=perf_counter(),process_time()
    out={}
    for i,k in enumerate(('current','late','same','irrelevant')):
        scores=Counter(cases=0,correct=0,proved=0,ambiguous=0,stale_control_wrong=0,
                       independent_control_wrong=0)
        for initial,events,target,want,baseline in panel(448182+i*851,k,192):
            r=solve(initial,events,target)
            scores['cases']+=1
            scores['correct']+=r.values==want
            scores[r.status]+=1
            scores['stale_control_wrong']+=baseline!=want
            if k=='same':
                scores['independent_control_wrong']+=solve(initial,events,target,independent=True).values!=want
        out[k]=dict(scores)
    return dict(panels=out,wall_s=perf_counter()-t,cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert all(r['cases']==r['correct'] for r in data['panels'].values())

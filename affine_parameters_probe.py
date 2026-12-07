"""Independent affine basis and corner evaluation for shared input cancellation."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from affine_slice import Write
from affine_parameters import Assignment,reduce_query


def forward(v,events,query,p):
    s=list(v)
    for e in events:
        a=e.write
        s[a.dst]=sum(s[j]*k for j,k in a.terms)+a.const+sum(p[n]*k for n,k in e.inputs)
    return s[query]


def witness(v,events,q,bounds):
    zero={k:Q(0) for k in bounds}
    base=forward(v,events,q,zero)
    slopes={k:forward(v,events,q,zero|{k:Q(1)})-base for k in bounds}
    low=high=base
    for k,g in slopes.items():
        if not g:
            continue
        a,b=bounds[k]
        if g<0:
            a,b=b,a
        low=None if a is None or low is None else low+a*g
        high=None if b is None or high is None else high+b*g
    if all(a is not None and b is not None for a,b in bounds.values()):
        all_worlds=[forward(v,events,q,dict(zip(bounds,p))) for p in product(*bounds.values())]
        if (low,high)!=(min(all_worlds),max(all_worlds)):
            raise AssertionError('corner audit')
    return (low,high),tuple(sorted((k,s) for k,s in slopes.items() if s))


def panel(seed,mode,n):
    rng=random.Random(seed)
    for _ in range(n):
        v=tuple(Q(rng.randint(-9,12),rng.randint(1,5)) for _ in range(4))
        delta=Q(rng.randint(-15,15),rng.randrange(1,7))
        bounds={'x':(None,None),'y':(None,None)}
        if mode in ('shared','independent'):
            w=(
                Assignment(Write(0,(),delta),(('x',1),)),
                Assignment(Write(1,()),(('x' if mode=='shared' else 'y',1),)),
                Assignment(Write(2,((0,1),(1,-1)))),
            )
            query=2
        else:
            if mode=='bounded':
                bounds={'x':(Q(-3,2),Q(4,3)),'y':(Q(0),Q(6,5))}
            w=tuple(Assignment(Write(rng.randrange(4),
                                     tuple((rng.randrange(4),Q(rng.randint(-2,3),rng.randrange(1,4)))
                                           for _ in range(rng.randrange(3))),rng.randrange(-2,5)),
                               tuple((rng.choice(('x','y')),rng.randrange(-2,4)) for _ in range(rng.randrange(3))))
                    for _ in range(rng.randrange(3,16)))
            query=rng.randrange(4)
        yield v,w,query,bounds


def run():
    t,cpu=perf_counter(),process_time()
    panels={}
    for i,k in enumerate(('shared','independent','bounded','mixed')):
        scores=Counter(cases=0,exact=0,proved=0,range=0,unbounded=0,improved_from_shared=0)
        for v,w,q,bounds in panel(389776+i*913,k,192):
            got=reduce_query(v,w,q,bounds)
            ref,dependencies=witness(v,w,q,bounds)
            scores['cases']+=1
            scores['exact']+=((got.minimum,got.maximum),got.dependencies)==(ref,dependencies)
            scores[got.status]+=1
            scores['unbounded']+=None in ref
            if k=='shared':
                replaced=(w[0],Assignment(w[1].write,(('y',1),)),w[2])
                scores['improved_from_shared']+=reduce_query(v,replaced,q,bounds).status!='proved' and got.status=='proved'
        panels[k]=dict(scores)
    return dict(panels=panels,wall_s=perf_counter()-t,cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    report=run()
    a.out.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    assert all(x['cases']==x['exact'] for x in report['panels'].values())

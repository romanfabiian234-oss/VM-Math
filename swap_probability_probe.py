"""Forward enumeration and failure of multiplying separate origin marginals."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from swap_probability import conditional,distribution


def oracle(n,ops,q):
    out=defaultdict(Q)
    for path in product((0,1),repeat=len(ops)):
        state=list(range(n))
        weight=Q(1)
        for (a,b,p),on in zip(ops,path):
            if on:
                state[a],state[b]=state[b],state[a]
            weight*=p if on else 1-p
        if weight:
            out[tuple(state[x] for x in q)]+=weight
    return dict(out)


def inputs(seed,mode,cases):
    r=random.Random(seed)
    for _ in range(cases):
        n=r.randint(4,9)
        q=tuple(r.sample(range(n),2))
        if mode=='coupled':
            ops=((q[0],q[1],r.choice((Q(1,3),Q(1,2),Q(2,3)))),)
        elif mode=='disjoint':
            a,b=r.sample([x for x in range(n) if x not in q],2)
            ops=((q[0],a,Q(1,2)),(q[1],b,Q(1,3)))
        else:
            ops=tuple((*r.sample(range(n),2),r.choice((Q(0),Q(1,4),Q(2,3),Q(1))))
                      for _ in range(r.randrange(4,10)))
        yield n,ops,q


def run():
    start,cpu=perf_counter(),process_time()
    out={}
    for i,k in enumerate(('coupled','disjoint','random')):
        s=Counter(cases=0,exact=0,conditional_exact=0,independent_wrong=0,condition_changes=0,
                  inconsistent_condition=0,peak=0)
        for n,ops,q in inputs(836186+i*587,k,192):
            got=distribution(n,ops,q)
            want=oracle(n,ops,q)
            a=distribution(n,ops,(q[0],)).masses
            b=distribution(n,ops,(q[1],)).masses
            controls={(x[0],y[0]):p*r for x,p in a.items() for y,r in b.items()}
            status,mass,refine=conditional(got,1,q[1])
            true_p=sum(p for (u,v),p in want.items() if v==q[1])
            want_cond={(u,v):p/true_p for (u,v),p in want.items() if v==q[1]} if true_p else {}
            s['cases']+=1
            s['exact']+=got.masses==want
            s['conditional_exact']+=(mass,refine)==(true_p,want_cond)
            s['independent_wrong']+=controls!=want
            s['inconsistent_condition']+=status=='impossible'
            if status=='exact':
                altered=sum(p for (u,v),p in refine.items() if u==q[0])
                s['condition_changes']+=altered!=a.get((q[0],),0)
            s['peak']=max(s['peak'],got.peak)
        out[k]=dict(s)
    return dict(panels=out,cpu_s=process_time()-cpu,wall_s=perf_counter()-start,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=run()
    a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    assert all(v['cases']==v['exact']==v['conditional_exact'] for v in d['panels'].values())

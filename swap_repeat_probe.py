"""Check kernel powers against ordinary sequential inference and large idempotent cases."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time
from swap_probability import distribution
from swap_repeat import repeats


def run():
    t,cpu=perf_counter(),process_time()
    r=random.Random(611718)
    smoke=Counter(cases=0,exact=0)
    for _ in range(288):
        n=r.randrange(3,9)
        q=r.randrange(n)
        block=tuple((*r.sample(range(n),2),r.choice((Q(1,2),Q(1,3),Q(3,5),Q(0),Q(1))))
                    for _ in range(r.randrange(1,8)))
        loops=r.randrange(0,14)
        a=repeats(n,block,q,loops)
        b=distribution(n,block*loops,(q,))
        smoke['cases']+=1
        smoke['exact']+=a.status==b.status=='exact' and a.masses==b.masses
    result=[]
    for tag,n,block,q,loops in (
        ('sparse',8,((0,1,Q(1,2)),(3,5,Q(1,2))),1,1600),
        ('mixed',8,((0,1,Q(1,3)),(1,2,Q(1,2)),(2,3,Q(1,5)),(3,6,Q(1,2))),2,220),
        ('identity',8,((5,4,Q(1)),(4,5,Q(1))),6,2500),
    ):
        beg=perf_counter()
        a=repeats(n,block,q,loops)
        mid=perf_counter()
        b=distribution(n,block*loops,(q,))
        stop=perf_counter()
        result.append(dict(name=tag,steps=len(block)*loops,exact=a.masses==b.masses and a.status==b.status=='exact',
                           power_s=mid-beg,sequential_s=stop-mid,matrix_products=a.transitions,
                           sequential_world_updates=b.transitions))
    beg=perf_counter()
    long=repeats(6,((0,1,Q(1,2)),),0,1_000_000_000)
    billion=dict(wall_s=perf_counter()-beg,exact=long.masses=={(0,):Q(1,2),(1,):Q(1,2)},products=long.transitions)
    return dict(smoke=smoke,scales=result,one_billion=billion,wall_s=perf_counter()-t,
                cpu_s=process_time()-cpu,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=run()
    a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    assert d['smoke']['cases']==d['smoke']['exact'] and d['one_billion']['exact']
    assert all(x['exact'] for x in d['scales'])

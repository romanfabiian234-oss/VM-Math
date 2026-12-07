"""Validate lifted repeating blocks against joint finite-world trajectories."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time
from swap_flag_prob import Flag,infer
from swap_repeat import repeats
from swap_repeat_shared import shared_repeats


def run():
    t,cpu=perf_counter(),process_time()
    r=random.Random(8101371)
    stats=Counter(cases=0,exact=0,incorrect_redraw=0)
    for _ in range(288):
        n=r.randrange(3,9)
        q=r.randrange(n)
        box=tuple((*r.sample(range(n),2),r.choice((Flag('one'),Flag('two',False),Q(1,2),Q(1,3),Q(1))))
                  for _ in range(r.randrange(1,6)))
        p={'one':Q(1,3),'two':Q(1,5)}
        loops=r.randrange(0,18)
        exact=shared_repeats(n,box,q,loops,p)
        ref=infer(n,box*loops,(q,),p)
        marginal=tuple((a,b,(p[k.name] if k.positive else 1-p[k.name])
                        if isinstance(k,Flag) else k) for a,b,k in box)
        naive=repeats(n,marginal,q,loops)
        stats['cases']+=1
        stats['exact']+=exact.status==ref.status=='exact' and exact.masses==ref.masses
        stats['incorrect_redraw']+=naive.masses!=ref.masses
    x=shared_repeats(3,((0,1,Flag('one')),),0,1_000_000_000,{'one':Q(1,2)})
    y=repeats(3,((0,1,Q(1,2)),),0,1_000_000_000)
    return dict(smoke=stats,billion_fixed_stays=x.masses=={(0,):Q(1)},
                billion_redrawn_uniform=y.masses=={(0,):Q(1,2),(1,):Q(1,2)},
                wall_s=perf_counter()-t,cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=run()
    a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    assert d['smoke']['cases']==d['smoke']['exact'] and d['billion_fixed_stays'] and d['billion_redrawn_uniform']

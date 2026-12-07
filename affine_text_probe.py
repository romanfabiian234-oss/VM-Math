"""End-to-end partial ledger statements; all expected values built independently."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from affine_text import solve

NAMES=('Ada','Belle','Chen','Dora','Etta','Finn','Iris','Juno')


def run():
    t,cpu=perf_counter(),process_time()
    r=random.Random(198718197)
    panels={}
    for case in ('dead', 'overwritten', 'shared', 'bounded', 'independent','unsupported'):
        totals=Counter(cases=0,exact=0,proved=0,range=0,unsupported=0)
        for n in range(180):
            a,b,c=r.sample(NAMES,3)
            start={a:r.randrange(1,25),b:r.randrange(1,25),c:r.randrange(1,25)}
            x=r.randrange(-15,12)
            p=q=None
            if case=='dead':
                events=(f"Only {b}'s balance changes; its new balance is unknown.",
                        f'{a} gains {x} credits.')
                v=start[a]+x
            elif case=='overwritten':
                events=(f'Only {a}\'s balance changes; its new balance is unknown.',
                        f'{b} sets the balance equal to {a}\'s.',
                        f'{a} now holds {x} credits.')
                v=x
            elif case=='shared':
                events=(f'{a} gains an amount denoted a{n}.',f'{b} gains an amount denoted a{n}.',
                        f'{a} loses {x} credits.')
                q=b
                v=start[a]-start[b]-x
            elif case=='bounded':
                events=(f'{a} gains an amount denoted b{n}.',f'{b} gains an amount denoted c{n}.',
                        f'Amount b{n} is between 0.25 and 3.5 credits.',
                        f'Amount c{n} is between 1.25 and 1.75 credits.')
                q=b
                p=(Q(start[a]-start[b])-Q(3,2),Q(start[a]-start[b])+Q(9,4))
            elif case=='independent':
                events=(f'Only {a}\'s balance changes; its new balance is unknown.',
                        f'Only {b}\'s balance changes; its new balance is unknown.')
                q=b
                p=(None,None)
            else:
                events=(f'{a} gains {x} credits.',f'An unknown participant gave everyone but {b} more credits.')
            if case=='unsupported':
                expected=('unsupported',None,None)
            elif p is None:
                expected=('proved',Q(v),Q(v))
            else:
                expected=('range',*p)
            got=solve(start,events,query=a,subtract=q)
            totals['cases']+=1
            totals[got.status]+=1
            totals['exact']+=(got.status,got.minimum,got.maximum)==expected
        panels[case]=dict(totals)
    return dict(panels=panels,wall_s=perf_counter()-t,cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert all(x['cases']==x['exact'] for x in data['panels'].values())

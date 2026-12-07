"""Test coupled integrality when each observation alone looks possible."""
import argparse
from collections import Counter
import json
from math import gcd
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from ledger_joint import joint
from ledger_joint_probe import forward
from ledger_lattice import possible_lattice,screened_joint


def cases(seed, mode, count):
    r=random.Random(seed)
    for i in range(count):
        n=r.randrange(6,11)
        if mode=='coupled':
            p=r.choice((2,3,5,7,11))
            k=r.randrange(1,p)
            a=[1]+[r.randrange(-7,8) for _ in range(n-1)]
            z=[0]+[r.randrange(-5,6) for _ in range(n-1)]
            rows=tuple((x,k*x+p*y,r.randint(-7,8)) for x,y in zip(a,z))
        elif mode=='rank_one':
            k=r.choice((-7,-3,-1,1,4))
            p=2
            rows=tuple((a,a*k,r.randint(-7,8)) for a in [1]+[r.randint(-11,13) for _ in range(n-1)])
        elif mode=='gaps':
            p=2
            rows=((3,5,1),(5,7,2),(7,3,3),(0,0,4))
        else:
            p=2
            rows=tuple((r.randint(-9,10),r.randint(-7,8),r.randint(-7,8)) for _ in range(n))
        chosen=[r.randrange(2) for _ in rows]
        u=sum(a*b for (a,_,_),b in zip(rows,chosen))
        v=sum(a*b for (_,a,_),b in zip(rows,chosen))
        if mode=='gaps':
            u,v=r.choice(((4,4),(7,7),(10,10),(5,5)))
        elif mode in ('coupled','rank_one') or (mode=='random' and i%2):
            v+=r.randrange(1,p)
        yield rows,(u,v),r.randrange(-10,10)


def run():
    t,cpu=perf_counter(),process_time()
    panels={}
    for i,k in enumerate(('coupled','rank_one','gaps','random')):
        out=Counter(cases=0, exact=0, lattice_rejected=0, separate_moduli_rejected=0,
                    false_reject=0, inconsistent=0, bounded_control_unknown=0, bounded_screen_unknown=0)
        for w,q,b in cases(91371+i*733,k,192):
            truth=forward(w,q,b)
            x,y=q
            g1,g2=gcd(*(a for a,_,_ in w)),gcd(*(a for _,a,_ in w))
            raw=possible_lattice(((a,b) for a,b,_ in w),q)
            after=screened_joint(w,q,base=b)
            expected='inconsistent' if truth is None else 'proved' if truth[0]==truth[1] else 'ambiguous'
            out['cases']+=1
            out['exact']+=(after.values,after.status)==(truth,expected)
            out['lattice_rejected']+=not raw
            out['separate_moduli_rejected']+=bool((x%g1 if g1 else x) or (y%g2 if g2 else y))
            out['false_reject']+=not raw and truth is not None
            out['inconsistent']+=truth is None
            out['bounded_control_unknown']+=joint(w,q,base=b,budget=2).status=='unresolved'
            out['bounded_screen_unknown']+=screened_joint(w,q,base=b,budget=2).status=='unresolved'
        panels[k]=dict(out)
    return dict(panels=panels,cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert all(x['cases']==x['exact'] and not x['false_reject'] for x in data['panels'].values())

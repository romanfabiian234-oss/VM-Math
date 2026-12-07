"""Seeded independent replay and constrained-partition comparison."""
from collections import Counter
from fractions import Fraction as Q
import json
import random
from time import perf_counter
from affine_box import affine as A,minimize,verify
from constrained_box import seek,check


BOX=((-1,1),(-1,1))


def run():
    rng=random.Random(952017)
    groups={}
    for family in ('area','line','point','empty','oblique','singular'):
        counts=Counter()
        te=tb=0.0
        for n in range(30):
            x,y=Q(rng.randint(-14,14),19),Q(rng.randint(-14,14),17)
            sign=rng.choice((-1,1))
            if family=='area':
                gs=(A(1,1,-x),A(2,-1,y))
            elif family=='line':
                gs=(A(1,0,-x),A(-1,0,x))
            elif family=='point':
                gs=(A(1,0,-x),A(-1,0,x),A(0,1,-y),A(0,-1,y))
            elif family=='empty':
                gs=(A(1,1,-x),A(-1,-1,x-Q(1,64)))
            else:
                gs=(A(2,1,-x),A(-2,-1,x)) if family=='oblique' else (A(1,-1,-x),)
            if family=='singular':
                # Gradient vanishes on a line. The constrained region may remove part of it.
                p={(2,0):1,(1,1):2,(0,2):1,(1,0):-2*y,(0,1):-2*y,(0,0):y*y}
            else:
                p={(2,0):1,(0,2):sign,(1,1):rng.randint(-3,3),(1,0):x,(0,1):y}
            a=perf_counter()
            r=minimize(p,BOX,gs)
            assert verify(p,BOX,gs,r),(family,n,r)
            te+=perf_counter()-a
            counts['verified']+=1
            counts['empty' if r.optimum is None else 'exact']+=1
            assert (r.optimum is None)==(family=='empty')
            a=perf_counter()
            b=seek(p,BOX,gs,budget=24,tol=Q(1,1000))
            assert check(p,BOX,gs,b,tol=Q(1,1000))
            tb+=perf_counter()-a
            counts[b.status]+=1
            if r.optimum is not None:
                assert b.lower is not None and b.lower<=r.optimum
                assert b.upper is None or r.optimum<=b.upper
        groups[family]={**counts,'exact_ms':round(1000*te,2),'partition_ms':round(1000*tb,2)}
    return {'seed':952017,'cases_per_group':30,'partition_budget':24,'groups':groups}


if __name__=='__main__':
    print(json.dumps(run(),indent=2))

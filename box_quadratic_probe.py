"""Independent quadratic solutions; constrained and singular cases."""
from collections import Counter
from fractions import Fraction as Q
import json
from random import Random
import resource
from time import perf_counter
from box_quadratic import minimize,verify
from box2d import seek,check
from box2d_probe import case


def run():
    panels={}
    for k in ("bowls","indefinite","singular"):
        s,d=Counter(),Counter()
        for seed in range(25080,25120):
            r=Random(seed)
            if k=="bowls":
                p,b,truth=case(seed,"bowl")
            elif k=="indefinite":
                p={(1,1):r.choice((-9,6)),(2,0):r.randrange(-2,1),
                   (0,2):r.randrange(-2,1),(1,0):r.randrange(-7,8),
                   (0,1):r.randrange(-8,9),(0,0):r.randrange(-5,5)}
                # Concave in each coordinate separately: a minimum is at a corner.
                from box2d import evaluate
                b=((-2,4),(-1,7))
                truth=min(evaluate(p,x,y) for x in b[0] for y in b[1])
            else:
                a,bias=r.randrange(1,7),r.randrange(-2,3)
                p={(2,0):1,(1,1):2*a,(0,2):a*a,(1,0):-2*bias,
                   (0,1):-2*a*bias,(0,0):bias*bias}
                b=((-3,2),(-4,1))
                truth=0
            t=perf_counter()
            z=minimize(p,b)
            assert verify(p,b,z)
            d["quadratic"]+=perf_counter()-t
            assert z.optimum==truth
            t=perf_counter()
            got=seek(p,b,budget=25)
            assert check(p,b,got,"bernstein")
            d["general"]+=perf_counter()-t
            assert got.lo<=truth<=got.hi
            s["verified"]+=1
            s["candidates"]+=len(z.candidates)
            s["general_"+got.status]+=1
        panels[k]={"counts":s,"seconds":d}
    return {"panels":panels,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

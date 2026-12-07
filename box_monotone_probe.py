"""Monotonicity bounds on coupled surfaces; exact recovery on known faces."""
from collections import Counter
from fractions import Fraction as Q
import json
from random import Random
import resource
from time import perf_counter
from box2d import seek,check
from box2d_probe import plus,sq,case


def build(seed,kind):
    r=Random(seed)
    if kind=="bowl":
        return case(seed,"bowl")
    box=((0,1),(-1,1))
    c=Q(r.randrange(-7,8),11)
    target=Q(r.randrange(-4,5),2)
    y={(0,1):1,(0,0):-c}
    if kind=="face":
        p=plus(sq(y),{(1,0):2,(1,1):Q(1,2),(0,0):target})
        truth=target # x=0, y=c; coefficient of x is strictly positive on [-1,1].
    elif kind=="flat-face":
        p=plus(sq(sq(y)),{(2,0):1,(1,1):0,(0,0):target})
        truth=target
    else:
        p={(0,0):target,(1,0):1,(0,1):-1,(1,1):Q(1,2)}
        truth=target-1
    return p,box,truth


def run():
    res={}
    for kind in ("face","flat-face","corner","bowl"):
        panel,dt=Counter(),Counter()
        for seed in range(18772,18792):
            p,b,known=build(seed,kind)
            for m in ("monotone","bernstein") if seed%2 else ("bernstein","monotone"):
                t=perf_counter()
                z=seek(p,b,method=m,budget=45,tol=Q(1,4000))
                assert check(p,b,z,m,tol=Q(1,4000))
                dt[m]+=perf_counter()-t
                assert z.lo<=known<=z.hi
                panel[m+"_"+z.status]+=1
                panel[m+"_splits"]+=z.splits
                panel[m+"_width_micro"]+=float(z.hi-z.lo)*1e6
        res[kind]={"counts":panel,"total_s_including_verification":dt}
    return {"panels":res,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

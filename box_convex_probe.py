"""Contrast certified convex support with the general partition method."""
from collections import Counter
from fractions import Fraction as Q
import json
from random import Random
import resource
from time import perf_counter
from box_convex import fast_min,verify_support
from box2d import seek,check
from box2d_probe import case,plus,sq


def sample(seed,group):
    r=Random(seed)
    if group in ("bowl","saddle"):
        return case(seed,group)
    a,b=Q(r.randrange(-8,9),11),Q(r.randrange(-8,9),13)
    cost=Q(r.randrange(-7,8),3)
    x={(1,0):1,(0,0):-a}
    y={(0,1):1,(0,0):-b}
    p=plus(sq(x),plus(sq(y),plus(sq(sq(x)),sq(sq(y)))))
    return plus(p,{(0,0):cost}),((-1,1),(-1,1)),cost


def run():
    d={}
    for group in ("bowl","quartic","saddle"):
        c,time=Counter(),Counter()
        for s in range(63910,63934):
            p,b,truth=sample(s,group)
            t=perf_counter()
            a=fast_min(p,b)
            if a.status!="not_certified":
                assert verify_support(p,b,a)
                assert a.lo<=truth<=a.hi
                c["convex_width_micro"]+=float(a.hi-a.lo)*1e6
            c["convex_"+a.status]+=1
            time["convex"]+=perf_counter()-t
            t=perf_counter()
            g=seek(p,b,budget=32)
            assert check(p,b,g,"bernstein")
            time["general"]+=perf_counter()-t
            assert g.lo<=truth<=g.hi
            c["general_"+g.status]+=1
            c["general_width_micro"]+=float(g.hi-g.lo)*1e6
        d[group]={"counts":c,"seconds":time}
    return {"panels":d,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

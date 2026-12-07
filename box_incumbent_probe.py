"""A proposed feasible point cannot relax a lower bound."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from box_incumbent import propose
from box2d import seek,check
from box2d_probe import case,plus,sq


def make(seed,kind):
    if kind!="valley":
        return case(seed,kind)
    r=Random(seed)
    a=Q(r.randrange(-5,6),7)
    d=Q(r.randrange(-4,5),9)
    k=Q(r.randrange(1,8),7)
    p=plus(sq({(1,0):1,(0,0):-a}),
        {u:16*v for u,v in sq({(0,1):1,(2,0):-k,(0,0):-d}).items()})
    return p,((-1,1),(-1,1)),Q(0)


def run():
    results={}
    for group in ("valley","multi","bowl"):
        stats,times=Counter(),Counter()
        for seed in range(67781,67799):
            p,b,truth=make(seed,group)
            opt=Q(1,500)
            outs={}
            for kind in ("base","coordinate") if seed%2 else ("coordinate","base"):
                t=perf_counter()
                proposals=propose(p,b) if kind=="coordinate" else ()
                a=seek(p,b,budget=36,tol=opt,starting=proposals)
                assert check(p,b,a,"bernstein",tol=opt)
                assert a.lo<=truth<=a.hi
                times[kind]+=perf_counter()-t
                stats[kind+"_"+a.status]+=1
                stats[kind+"_splits"]+=a.splits
                stats[kind+"_width_micro"]+=float(a.hi-a.lo)*1e6
                outs[kind]=a
            stats["coordinate_better_upper"]+=outs["coordinate"].hi<outs["base"].hi
        results[group]={"counts":stats,"seconds":times}
    return {"panels":results,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

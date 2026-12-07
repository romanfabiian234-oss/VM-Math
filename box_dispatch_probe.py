"""Route different nonlinear structures without changing the proof contract."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from box_dispatch import choose
from box_squares import expanded
from box_convex_probe import sample
from box2d_probe import case
from box2d import seek,check


def make(seed,shape):
    if shape=="bowl":
        a,b,c=case(seed,shape)
        return a,b,c,None,Q(0)
    if shape=="convex":
        a,b,c=sample(seed,"quartic")
        return a,b,c,None,Q(0)
    if shape=="multi":
        a,b,c=case(seed,shape)
        return a,b,c,None,Q(0)
    r=Random(seed)
    a,b=Q(r.randrange(-3,6),8),Q(r.randrange(-3,6),7)
    y=Q(r.randrange(-2,7),3)
    bank=((1,{(1,0):1,(0,0):-a}),(5,{(2,0):-1,(0,1):1,(0,0):-b}))
    p=expanded(bank,y)
    if shape=="incorrect":
        bank=bank[:1]+((4,bank[1][1]),)
    return p,((-1,1),(-1,1)),y,bank,y


def run():
    results={}
    for kind in ("bowl","convex","multi","given","incorrect"):
        o,t=Counter(),Counter()
        for seed in range(42961,42981):
            p,b,truth,parts,offset=make(seed,kind)
            for name in ("adaptive","general") if seed%2 else ("general","adaptive"):
                start=perf_counter()
                if name=="adaptive":
                    a=choose(p,b,parts=parts,offset=offset,budget=36)
                    o["route_"+a.route]+=1
                    o["proof_rejected"]+=a.factor_rejected
                else:
                    a=seek(p,b,budget=36)
                    assert check(p,b,a,"bernstein")
                t[name]+=perf_counter()-start
                assert a.lo<=truth<=a.hi
                o[name+"_"+a.status]+=1
                o[name+"_width_micro"]+=float(a.hi-a.lo)*1e6
        results[kind]={"counts":o,"seconds":t}
    return {"panels":results,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

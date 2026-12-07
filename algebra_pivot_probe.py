"""Sparse, banded and dense pivot controls; exact certificate checked for all."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from algebra_pivot import solve_pivot
from linear_goal import solve


def generate(seed,shape,n):
    r=Random(seed)
    x=[Q(r.randrange(-20,22),r.randrange(1,7)) for _ in range(n)]
    perm=list(range(n))
    r.shuffle(perm)
    count=n+seed%3-1
    bank=[]
    for j in range(count):
        if shape=="band":
            ids=list({perm[(j+i)%n] for i in r.sample(range(0,5),3)})
        else:
            # Fractional coefficients make the danger of intermediate growth measurable.
            ids=r.sample(range(n),min(n,3 if shape=="sparse" else 7))
        c={i:Q(r.choice((-7,-3,-1,1,2,5)),r.choice((1,1,2,3))) for i in ids}
        bank.append((c,sum(c[i]*x[i] for i in ids)))
    if seed%7==0:
        a,b=bank[0]
        bank.append((a,b+Q(1,5)))
    r.shuffle(bank)
    return (n,tuple(bank),{i:r.choice((-2,-1,1,2)) for i in r.sample(range(n),2)})


def run():
    raw={}
    for shape,n in (("sparse",18),("band",24),("dense",18)):
        c,times=Counter(),Counter()
        for i in range(62200,62236):
            p=generate(i,shape,n)
            truth=solve(*p)
            c["control_"+truth.status]+=1
            for name in ("fixed","markowitz","tallest","lookahead"):
                t=perf_counter()
                v=solve_pivot(*p,mode=name)
                times[name]+=perf_counter()-t
                assert v.claim.status==truth.status
                if truth.status=="proved":
                    assert v.claim.answer==truth.answer
                c[name+"_terms"]+=v.update_terms
                c[name+"_fill"]+=v.projected_fill
                c[name+"_bits"]+=v.coefficient_bits
                c[name+"_peak"]=max(c[name+"_peak"],v.peak_nonzero)
        raw[shape]={"counts":c,"times_s":times}
    return {"panels":raw,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

"""Evaluate exact cost/error Pareto search and redundant parallel measurements."""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
from random import Random
import json
import resource
from time import perf_counter
import sympy as sp
from measured_range import Sensor,tolerance_plan,sparse_tolerance_plan


def exhausted(sensors,target,tol):
    mats=[(s.cost,s.radius,sp.Matrix([s.row.get(i,0) for i in range(3)])) for s in sensors]
    target=sp.Matrix([target.get(i,0) for i in range(3)])
    best=None
    for k in (1,2,3):
        for wr in combinations(mats,k):
            fee=sum(x[0] for x in wr)
            if best is not None and best<=fee:
                continue
            a=sp.Matrix.hstack(*(x[2] for x in wr))
            if a.rank()!=k:
                continue
            result=sp.linsolve((a,target))
            if result is sp.EmptySet:
                continue
            x=next(iter(result))
            err=sum(abs(Q(a))*v[1] for a,v in zip(x,wr))
            if err<=tol:
                best=fee
    return best


def run():
    scores={}
    for group,K in (("tiny-gold",6),("proportional",12),("sparse",10)):
        sums,counts=Counter(),Counter()
        for seed in range(61090,61102):
            r=Random(seed)
            m=[]
            for i in range(K):
                if group=="proportional":
                    rr=[(1,0,1),(0,1,0),(0,0,1)][i%3]
                    scale=1+i//3
                    ron=tuple(x*scale for x in rr)
                else:
                    ron=tuple(r.choice((-2,-1,0,1,2)) for _ in range(3))
                m.append(Sensor(dict(enumerate(ron)),Q(r.randrange(1,10),8),r.randrange(1,9)))
            q={0:1,1:-1,2:1}
            tol=Q(r.randrange(1,9),8)
            seen={}
            for method in ("sparse","exhaustive") if seed%2 else ("exhaustive","sparse"):
                t=perf_counter()
                seen[method]=(sparse_tolerance_plan if method=="sparse" else
                              tolerance_plan)(3,(),q,m,tol,max_visits=20000 if method=="sparse" else 128)
                sums[method]+=perf_counter()-t
                counts[method+"_visits"]+=seen[method][-1]
            a,b=seen["sparse"],seen["exhaustive"]
            if b[0]!="resource_bound":
                assert a[:2]==b[:2]
            counts["reference_"+b[0]]+=1
            t=perf_counter()
            cost=exhausted(m,q,tol)
            sums["independent"]+=perf_counter()-t
            assert a[1]==cost
            counts[a[0]]+=1
        scores[group]={"counts":counts,"seconds":sums}
    return {"panels":scores,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

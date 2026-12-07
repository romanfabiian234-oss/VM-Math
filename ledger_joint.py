"""Exact linear ledger extrema under two simultaneous observations."""
from collections import defaultdict

from ledger_bounds import LedgerResult, infer


def joint(weights, observed, *, base=0, budget=4096, max_branches=1_000_000):
    """Each triple (a,b,c) contributes c to the answer, a/b to two observations."""
    x,y=observed
    if any(type(v) is not int for v in (x,y,base,budget,max_branches)) or min(budget,max_branches)<1:
        raise ValueError("integer inputs and positive budgets required")
    buckets=defaultdict(list)
    lo=hi=base
    for a,b,c in weights:
        if any(type(w) is not int for w in (a,b,c)):
            raise ValueError("integer contributions required")
        if not a and not b:
            lo+=min(c,0)
            hi+=max(c,0)
        else:
            buckets[a,b].append(c)
    # Largest effects first, so suffix bounds prune strongly; absolute
    # ordering still allows signed contributions in either observation.
    groups=sorted(buckets.items(), key=lambda z: (sum(abs(a) for a in z[0]), z[0]), reverse=True)
    min_a=sum(len(v)*min(a,0) for (a,b),v in groups)
    max_a=sum(len(v)*max(a,0) for (a,b),v in groups)
    min_b=sum(len(v)*min(b,0) for (a,b),v in groups)
    max_b=sum(len(v)*max(b,0) for (a,b),v in groups)
    if not (min_a<=x<=max_a and min_b<=y<=max_b):
        return LedgerResult('inconsistent',None,0,0)
    frontier={(0,0):(lo,hi)}
    peak,work=1,0
    for (a,b),vals in groups:
        n=len(vals)
        min_a-=n*min(a,0)
        max_a-=n*max(a,0)
        min_b-=n*min(b,0)
        max_b-=n*max(b,0)
        vals.sort()
        prefixes=[0]
        for w in vals:
            prefixes.append(prefixes[-1]+w)
        advanced={}
        for (p,q),(low,high) in frontier.items():
            first,last=0,n
            for coeff,target,old,lower,upper in ((a,x,p,min_a,max_a),(b,y,q,min_b,max_b)):
                m,M=target-old-upper,target-old-lower
                if coeff<0:
                    m,M,coeff=-M,-m,-coeff
                if coeff:
                    first=max(first,-(-m//coeff))
                    last=min(last,M//coeff)
                elif not m<=0<=M:
                    last=-1
                    break
            for k in range(first,last+1):
                work+=1
                if work>max_branches:
                    return LedgerResult('unresolved',None,peak,work)
                key=(p+k*a,q+k*b)
                u,v=low+prefixes[k],high+prefixes[-1]-prefixes[n-k]
                if key in advanced:
                    r,s=advanced[key]
                    u,v=min(u,r),max(v,s)
                advanced[key]=(u,v)
                peak=max(peak,len(advanced))
                if len(advanced)>budget:
                    return LedgerResult('unresolved',None,peak,work)
        if not advanced:
            return LedgerResult('inconsistent',None,peak,work)
        frontier=advanced
    got=frontier[(x,y)]
    return LedgerResult('proved' if got[0]==got[1] else 'ambiguous',got,peak,work)


def marginals(weights, observations, *, base=0, budget=4096):
    """Control: intersect independent answer intervals, ignoring joint feasibility."""
    w=tuple(weights)
    u=infer(((a,c) for a,b,c in w), observations[0],base=base,budget=budget)
    v=infer(((b,c) for a,b,c in w), observations[1],base=base,budget=budget)
    if u.status=='inconsistent' or v.status=='inconsistent':
        return None
    if u.values is None or v.values is None:
        return None
    lower,upper=max(u.values[0],v.values[0]),min(u.values[1],v.values[1])
    return (lower,upper) if lower<=upper else None

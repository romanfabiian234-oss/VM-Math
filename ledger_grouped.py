"""Group indistinguishable observation effects before exact ledger search."""
from collections import defaultdict

from ledger_bounds import LedgerResult


def grouped(weights, observed, *, base=0, budget=4096, max_branches=1_000_000):
    if any(type(v) is not int for v in (observed,base,budget,max_branches)) or min(budget,max_branches)<1:
        raise ValueError("integer inputs and positive budgets required")
    groups=defaultdict(list)
    lo=hi=base
    for a,b in weights:
        if type(a) is not int or type(b) is not int:
            raise ValueError("integer contributions required")
        if not a:
            lo+=min(0,b)
            hi+=max(0,b)
            continue
        if a<0:
            # Flip the Boolean variable and retain its fixed contributions.
            observed-=a
            lo+=b
            hi+=b
            a,b=-a,-b
        groups[a].append(b)
    remain=sum(a*len(v) for a,v in groups.items())
    if observed<0 or observed>remain:
        return LedgerResult('inconsistent',None,0,0)
    frontier={0:(lo,hi)}
    peak, work=1,0
    for a, values in sorted(groups.items(),reverse=True):
        remain-=a*len(values)
        values.sort()
        lows, highs=[0],[0]
        for b,c in zip(values,reversed(values)):
            lows.append(lows[-1]+b)
            highs.append(highs[-1]+c)
        advanced={}
        for s,(low,high) in frontier.items():
            first=max(0,-((s+remain-observed)//a))
            last=min(len(values),(observed-s)//a)
            for k in range(first,last+1):
                work+=1
                if work>max_branches:
                    return LedgerResult('unresolved',None,peak,work)
                new=s+k*a
                u,v=low+lows[k],high+highs[k]
                if new in advanced:
                    x,y=advanced[new]
                    u,v=min(u,x),max(v,y)
                advanced[new]=(u,v)
                peak=max(peak,len(advanced))
                if len(advanced)>budget:
                    return LedgerResult('unresolved',None,peak,work)
        if not advanced:
            return LedgerResult('inconsistent',None,peak,work)
        frontier=advanced
    values=frontier[observed]
    return LedgerResult('proved' if values[0]==values[1] else 'ambiguous',values,peak,work)

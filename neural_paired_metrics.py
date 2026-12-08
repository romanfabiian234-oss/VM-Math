"""Report paired correct-answer changes without storing example identifiers."""
from math import comb


def paired_changes(before,after):
    a,b=set(before),set(after)
    lost,gained=len(a-b),len(b-a)
    n=lost+gained
    # Exploratory exact McNemar test, not adjusted for multiple experiments.
    p=1.0 if not n else min(1.,2.*(sum(comb(n,j) for j in range(min(lost,gained)+1))/(1<<n)))
    return dict(both=len(a&b),gained=gained,lost=lost,delta=gained-lost,discordant=n,p_exploratory=p)

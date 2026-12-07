"""Independent complete truth-table verification of small parsed instances."""
from functools import lru_cache
from pronto_horn import Unsupported
from pronto_sat import Cap,ground_clause,problem


@lru_cache(maxsize=5)
def bitmap(n):
    worlds=1<<n
    all_ones=(1<<worlds)-1
    values=[all_ones]
    for i in range(n):
        width=1<<i
        values.append((all_ones//((1<<width)+1))<<width)
    return all_ones,tuple(values)


def models(clauses,n,*,cap=17):
    if type(n) is not int or n>cap or n<0:
        raise Cap('independent truth-table variable limit')
    mask,singles=bitmap(n)
    left=mask
    for c in clauses:
        passed=0
        for v in c:
            m=singles[abs(v)]
            passed|=m if v>0 else mask^m
        left&=passed
        if not left:
            break
    return left


def classify(context,query,*,ground_parser=ground_clause):
    try:
        a,b,c,n=problem(context,query,ground_parser=ground_parser)
        m=models(a,n)
        if not m:
            return 'inconsistent',n
        if not m&models(c,n):
            return 'proved',n
        if not m&models(b,n):
            return 'refuted',n
        return 'undetermined',n
    except Unsupported:
        return 'unsupported',None
    except Cap:
        return 'unresolved',None

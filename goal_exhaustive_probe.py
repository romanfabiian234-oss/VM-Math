"""Independent enumeration of all small fact subsets, including conflicts/cycles."""
from collections import Counter
from itertools import combinations
import json
import random
import resource
from time import perf_counter
from goal_slice import Theory, fact_antichains, replay, witness


def independent_fixedpoint(facts,rules):
    """Re-scan each logical implication as a set constraint, not a witness trace."""
    reach = set(facts)
    while True:
        nxt = reach | {head for body,head in rules if set(body) <= reach}
        if nxt == reach:
            return reach
        reach = nxt


def audit():
    stats={i:Counter() for i in (1,2,4,8)}
    timing=Counter()
    gold_cases=Counter()
    for seed in range(5900,6380):
        r=random.Random(seed)
        facts=tuple(r.sample(range(9),6))
        query=(9,10)
        rules=list((tuple(sorted(r.sample(range(11),r.choice((1,2,2,3))))),
                   r.randrange(11)) for _ in range(20))
        if seed%11==0:
            rules.append(((),r.choice(query)))
        a=Theory(facts,tuple(rules),query,0)
        t=perf_counter()
        available=set(query) & independent_fixedpoint(facts,a.rules)
        brute={}
        for size in range(4):
            for subset in combinations(facts,size):
                for g in set(query)&independent_fixedpoint(subset,a.rules):
                    brute.setdefault(g,size)
        timing["enumerate"]+=perf_counter()-t
        gold_cases.update(queries=len(query), full=len(available),
                          limited=len(brute), conflicts=int(len(brute)==2),
                          no_limited=int(not brute))
        for width in stats:
            t=perf_counter()
            got,work=fact_antichains(a,3,width)
            timing[str(width)]+=perf_counter()-t
            assert set(got)<=brute.keys()
            for g,fs in got.items():
                assert g in independent_fixedpoint(fs,a.rules)
                assert replay(fs,a.rules,g,witness(fs,a.rules,g))
            stats[width].update(solved=len(got),minimized=sum(len(fs)==brute[g]
                               for g,fs in got.items()), visits=work)
    return {"oracle":gold_cases,"widths":stats,"wall_s":timing,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))

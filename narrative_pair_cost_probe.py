"""Brute conditional partitions with varying acquisition costs."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from random import Random
import json
import resource
from time import perf_counter
from narrative_ambiguity import Step
from narrative_pairs import budgeted_policy,paired,policy


def independent_paths(steps,q):
    t=[j for j,s in enumerate(steps) if s.role=="either"]
    out=[]
    for ways in product((0,1),repeat=len(t)):
        assume=dict(zip(t,ways))
        values={}
        for j,s in enumerate(steps):
            if s.role=="anchor":
                values[s.a]=s.value
                continue
            a,b=(s.b,s.a) if assume[j] else (s.a,s.b)
            v=values[a]-s.value
            if v<0:
                break
            values[a]=v
            values[b]+=s.value
        else:
            out.append((values[q],assume))
    return out


def brute(rows,costs,remaining):
    no=len({q for q,m in rows})
    best=(no,0)
    if not remaining:
        return best
    for first,fee in costs.items():
        if fee>remaining:
            continue
        outcomes=[]
        for sign in (0,1):
            conditional=[q for q in rows if q[1][first]==sign]
            if not conditional:
                continue
            local=[(len({q for q,m in conditional}),0)]
            for second,cost in costs.items():
                if second==first or cost+fee>remaining:
                    continue
                next_n=max(len({q for q,m in conditional if m[second]==s}) for s in (0,1))
                local.append((next_n,cost))
            outcomes.append(local)
        if outcomes:
            for complete in product(*outcomes):
                best=min(best,(max(n for n,k in complete),fee+max(k for n,k in complete)))
    return best


def run():
    result=Counter()
    t=perf_counter()
    for seed in range(49722,49842):
        rng=Random(seed)
        people=tuple("abcd")
        steps=[Step("anchor",a,Q(rng.randrange(4,22)),"money") for a in people]
        for _ in range(7):
            a,b=rng.sample(people,2)
            steps.append(Step("either",a,Q(rng.randrange(1,13)),"money",b))
        q=rng.choice(people)
        result["worked_models"]+=1
        p=paired(steps,q)
        paths=independent_paths(steps,q)
        if not paths:
            result["inconsistent"]+=1
            continue
        costs={i:rng.randrange(1,5) for i in range(4,11)}
        limit=3
        res=budgeted_policy(p,costs,limit)
        oracle=brute(paths,costs,limit)
        assert res[:2]==oracle
        result["policy_agreement"]+=1
        result["unaffordable_optimal_if_cost_ignored"]+=int(
                            res[0]>policy(p,"optimal")[0])
        result["worst_after_budget"]+=res[0]
        result["worst_before"]+=len(p.possible)
    return {"counts":result,"wall_s":perf_counter()-t,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

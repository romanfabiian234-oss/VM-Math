"""Check all marginal answers; compare single traversal to fixed-direction reruns."""
from collections import Counter
from dataclasses import replace
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from narrative_ambiguity import Step,calculate
from narrative_ask import tagged,pick_question


def no_pos(s):
    return s.values if s.status in ("proved","ambiguous") else ()


def run():
    times=Counter()
    totals=Counter()
    for i in range(50881,51041):
        r=Random(i)
        users=tuple("abcd")
        steps=[Step("anchor",a,Q(r.randrange(8,23)),"mass") for a in users]
        for j in range(7):
            a,b=r.sample(users,2)
            steps.append(Step("either",a,Q(r.randrange(1,10)),"mass",b))
            if j==4 and i%3==0:
                steps.append(Step("observe",r.choice(users),Q(r.randrange(1,28)),"mass"))
        who=r.choice(users)
        t=perf_counter()
        z=tagged(steps,who)
        times["tagged"]+=perf_counter()-t
        start=perf_counter()
        scope=calculate(steps,who,project=True)
        assert z.possible==no_pos(scope)
        if z.status!="complete":
            counts=0
        else:
            counts=len(z.possible)
            for j,f,b in z.options:
                base=steps[j]
                alternatives=(replace(base,role="transfer"),replace(base,role="transfer",a=base.b,b=base.a))
                a,c=[no_pos(calculate(steps[:j]+[w]+steps[j+1:],who,project=True))
                                     for w in alternatives]
                assert (f,b)==(a,c)
                totals["marginal_checks"]+=2
        times["reruns"]+=perf_counter()-start
        totals[z.status]+=1
        totals["tagged_steps"]+=z.visits
        p=pick_question(z)
        if p is not None:
            best={j:max(len(a),len(b)) for j,a,b in z.options}
            totals["before"]+=counts
            totals["aftermath_worst"]+=best[p]
            totals["closest_worst"]+=best[z.options[-1][0]]
            totals["ask_informative"]+=1
            assert best[p]<counts
    return {"counts":totals,"times_s":times,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

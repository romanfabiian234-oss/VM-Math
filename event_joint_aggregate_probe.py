"""Independent paired totals and chronology, including false marginal compatibility."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from random import Random
from time import perf_counter
import json
import resource
from event_joint_aggregate import measure
from event_presence import Flagged
from narrative_ambiguity import Step


def estimated_worlds(op,bank,start,target,want):
    ans=set()
    for bits in product((0,1),repeat=len(op)):
        if tuple(sum(z[k]*f for z,f in zip(bank,bits)) for k in (0,1))!=want:
            continue
        stock=dict(start)
        for (a,b,v),f in zip(op,bits):
            if f:
                stock[a]-=v
                stock[b]+=v
                if stock[a]<0:
                    break
        else:
            ans.add(stock[target])
    return tuple(sorted(ans))


def run():
    summary={}
    for fam in ("paired-realizable","individually-compatible","duplicated-bank"):
        sums,times=Counter(),Counter()
        for seed in range(82541,82611):
            r=Random(seed)
            people=tuple("abc")
            n=10
            start={p:Q(r.randrange(12,28)) for p in people}
            events=[Flagged(Step("anchor",p,v,"mass")) for p,v in start.items()]
            transitions=[]
            banks=[]
            for j in range(n):
                a,b=r.sample(people,2)
                q=Q(r.randrange(2,10))
                pair=(j%4+2,j%4+2) if fam=="duplicated-bank" else (r.randrange(1,9),r.randrange(2,11))
                banks.append(pair)
                transitions.append((a,b,q))
                events.append(Flagged(Step("transfer",a,q,"mass",b),"uncertain"))
            lhs=tuple(r.randrange(2) for _ in banks)
            rhs=tuple(r.randrange(2) for _ in banks) if fam=="individually-compatible" else lhs
            want=(sum(w[0]*p for w,p in zip(banks,lhs)),sum(w[1]*p for w,p in zip(banks,rhs)))
            who=r.choice(people)
            cert=estimated_worlds(transitions,banks,start,who,want)
            opt={i+len(start):w for i,w in enumerate(banks)}
            for m in ("joint","marginal"):
                t=perf_counter()
                a=measure(events,who,want,opt,mode=m)
                times[m]+=perf_counter()-t
                assert a.result.values==cert
                sums[m+"_"+a.result.status]+=1
                sums[m+"_nodes"]+=a.result.visits
                sums[m+"_precomputed"]+=a.precomputed
            sums["independent_control"]+=1
        summary[fam]={"counts":sums,"times_s":times}
    return {"panels":summary,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

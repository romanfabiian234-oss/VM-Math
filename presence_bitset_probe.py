"""A compressed state count preserves exact alternatives and explicit budgets."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from event_presence import Flagged,possible
from narrative_ambiguity import Step
from presence_bitset import packed


def run():
    rs={}
    for group in ("small","balanced-cycle","late-wide"):
        totals,times=Counter(),Counter()
        for i in range(39010,39030):
            r=Random(i)
            actors=("a","b","c")
            events=[Flagged(Step("anchor",p,Q(70+r.randrange(4)),"mass"))
                    for p in actors]
            n=9 if group=="small" else 60 if group=="balanced-cycle" else 30
            for j in range(n):
                a,b=(("a","b") if j%2 else ("b","a")) if group=="balanced-cycle" else r.sample(actors,2)
                u=Q(1) if group=="balanced-cycle" else Q(2**(j//2)) if group=="late-wide" else Q(r.randrange(1,7))
                events.append(Flagged(Step("transfer",a,u,"mass",b),"uncertain"))
            outputs={}
            prefix=15 if group=="late-wide" else n//2
            for k,fn in (("original",possible),("packed",packed)):
                t=perf_counter()
                ans=fn(events,"a",1,prefix,cap=512)
                times[k]+=perf_counter()-t
                totals[k+"_"+ans.status]+=1
                totals[k+"_work"]+=ans.visits
                totals[k+"_peak"]=max(totals[k+"_peak"],ans.peak_states)
                outputs[k]=ans
            z,a=outputs["original"],outputs["packed"]
            if z.status!="resource_bound" and a.status!="resource_bound":
                assert (z.values,z.status)==(a.values,a.status)
            if group=="small":
                wide=packed(events,"a",1,relaxed=(prefix-2,prefix+2))
                ps={x for count in range(prefix-2,prefix+3)
                    for x in possible(events,"a",1,count).values}
                assert tuple(sorted(ps))==wide.values
                totals["interval_count_verified"]+=1
        rs[group]={"counts":totals,"times_s":times}
    return {"panels":rs,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

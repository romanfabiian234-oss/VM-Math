"""Route unique-scanned events through the existing algebraic subset proof."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from event_aggregate import adaptive_aggregate,infer
from event_presence import Flagged
from narrative_ambiguity import Step


def run():
    report={}
    for mode in ("wide-shuffled","held-dependency","short-nonunique"):
        a,times=Counter(),Counter()
        for seed in range(80031,80061):
            r=Random(seed)
            names=tuple("abcd")
            init={x:Q(150 if mode!="held-dependency" else 15) for x in names}
            ops=[Flagged(Step("anchor",x,v,"mass")) for x,v in init.items()]
            books=list(range(22 if mode=="wide-shuffled" else 10))
            r.shuffle(books)
            trace=[]
            selected=[]
            for j in books:
                x,y=r.sample(names,2)
                add=r.randrange(1,10)
                if mode=="held-dependency":
                    add+=6
                trace.append((x,y,add))
                selected.append(r.randrange(2))
                ops.append(Flagged(Step("transfer",x,Q(add),"mass",y),"uncertain"))
            weights={len(names)+i:5*(1<<j) if mode!="short-nonunique" else j%3+1
                     for i,j in enumerate(books)}
            total=sum(w*h for w,h in zip(weights.values(),selected))
            v=dict(init)
            m="proved"
            for (x,y,z),bit in zip(trace,selected):
                if bit:
                    v[x]-=z
                    v[y]+=z
                if v[x]<0:
                    m="inconsistent"
                    break
            t=perf_counter()
            route,out=adaptive_aggregate(ops,"a",total,weights=weights,cap=512)
            times["adaptive"]+=perf_counter()-t
            a["used_"+route]+=1
            a["adaptive_"+out.status]+=1
            t=perf_counter()
            q=infer(ops,"a",total,weights=weights,mode="divisor",cap=512).result
            times["divisor"]+=perf_counter()-t
            a["divisor_"+q.status]+=1
            if mode!="short-nonunique":
                assert out.status==m and out.values==((v["a"],) if m=="proved" else ())
            elif q.status!="resource_bound":
                assert out.status==q.status and out.values==q.values
        report[mode]={"counts":a,"times_s":times}
    return {"panels":report,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

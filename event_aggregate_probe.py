"""Compare aggregate filters on small, sparse and nearly regular sums."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from random import Random
import json
import resource
from time import perf_counter
from event_aggregate import infer
from event_presence import Flagged
from narrative_ambiguity import Step


def brute(a,rows,picks,q,aggregate):
    vals=set()
    for flags in product((0,1),repeat=len(rows)):
        if sum(w*f for w,f in zip(picks,flags))!=aggregate:
            continue
        reg=dict(a)
        for (x,y,z),f in zip(rows,flags):
            if f:
                reg[x]-=z
                if reg[x]<0:
                    break
                reg[y]+=z
        else:
            vals.add(reg[q])
    return tuple(sorted(vals))


def run():
    outcomes={}
    for kind in ("small","distinct","regular","wide"):
        stats,dt=Counter(),Counter()
        for seed in range(64180,64210):
            r=Random(seed)
            names=tuple("abcd")
            anchors={a:Q(30_000+r.randrange(30)) for a in names}
            m=10 if kind=="small" else 18 if kind=="distinct" else 40 if kind=="regular" else 22
            batch=[]
            weights=[]
            for j in range(m):
                a,b=r.sample(names,2)
                v=r.randrange(1,12)
                batch.append((a,b,v))
                weights.append((v if j%3 else 0) if kind=="small" else
                               (1<<j) if kind=="distinct" and j<14 else
                               3*v if kind=="regular" else (1<<j))
            target="a"
            sample=[r.randrange(2) if kind!="distinct" or j<14 else 0 for j,_ in enumerate(weights)]
            total=sum(w*p for w,p in zip(weights,sample))
            events=[Flagged(Step("anchor",a,v,"mass")) for a,v in anchors.items()]
            offset=len(events)
            events.extend(Flagged(Step("transfer",a,Q(v),"mass",b),"uncertain") for a,b,v in batch)
            bank={i+offset:w for i,w in enumerate(weights)}
            for mode in ("final","range","suffix"):
                t=perf_counter()
                obj=infer(events,target,total,weights=bank,mode=mode,cap=2048 if kind=="small" else 512)
                dt[mode]+=perf_counter()-t
                z=obj.result
                stats[f"{mode}_{z.status}"]+=1
                stats[mode+"_work"]+=z.visits
                stats[mode+"_peak"]=max(stats[mode+"_peak"],z.peak_states)
                stats[mode+"_dense_backoff"]+=obj.clipped
                if kind=="small":
                    assert z.values==brute(anchors,batch,weights,target,total),(seed,mode,z)
                if kind=="distinct" and total<=20000 and mode=="suffix":
                    assert z.status=="proved"
                    assert z.values==(anchors[target]+sum((v if b==target else -v if a==target else 0)*x
                                                           for (a,b,v),x in zip(batch,sample)),)
        outcomes[kind]={"counts":stats,"times_s":dt}
    return {"panels":outcomes,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

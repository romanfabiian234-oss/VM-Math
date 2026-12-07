"""Certify temporal conclusions with explicitly unknown binary edge signs."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import random
import resource
import time

from temporal_composition import interval

BAD=(1,0)
BOUND=10

def validate(n,edges):
    if type(n) is not int or not 1<=n<=BOUND or not isinstance(edges,(tuple,list)) or not 1<=len(edges)<=BOUND:
        raise ValueError("bound")
    if any(type(e) is not int or not 0<=e<n or not (s is None or type(s) is int and s in (0,1)) for e,s in edges):
        raise ValueError("not a bounded binary sign")


def compact(n,edges):
    validate(n,edges)
    states={(0,n)}
    visits=0
    for e,s in edges:
        new=set()
        for lo,hi in states:
            visits+=1
            if lo>hi:
                new.add(BAD)
                continue
            if s is None or s==0:
                h=min(hi,e)
                new.add((lo,h) if lo<=h else BAD)
            if s is None or s==1:
                l=max(lo,e+1)
                new.add((l,hi) if l<=hi else BAD)
        states=new
    outcomes={-1 if l>h else l if l==h else -2 for l,h in states}
    return outcomes,visits


def oracle(n,edges):
    missing=sum(s is None for _,s in edges)
    out=set()
    for ss in product((0,1),repeat=missing):
        it=iter(ss)
        out.add(interval(n,[(e,next(it) if s is None else s) for e,s in edges]))
    return out,2**missing


def panels(seed,count):
    r=random.Random(seed)
    for i in range(count):
        n=r.randint(2,8)
        k=r.randint(3,10)
        actual=[(r.randrange(n),r.randrange(2)) for _ in range(k)]
        missing=set(r.sample(range(k),r.randint(1,k)))
        known=[(e,None if j in missing else s) for j,(e,s) in enumerate(actual)]
        yield n,known,interval(n,actual)


def run():
    now=time.process_time()
    c=Counter()
    perf=Counter()
    sizes=Counter()
    for n,edges,gold in panels(120091,640):
        a,v=compact(n,edges)
        b,k=oracle(n,edges)
        c["total"]+=1
        c["oracle_mismatches"]+=int(a!=b)
        perf["compact_interval_visits"]+=v
        perf["exhaustive_complete_assignments"]+=k
        perf["peak_exhaustive_cases_for_one_question"]=max(perf["peak_exhaustive_cases_for_one_question"],k)
        p=next(iter(a)) if len(a)==1 else None
        if p is None:
            c["still_refused"]+=1
        else:
            c["certified"]+=1
            c["certified_wrong"]+=int(p!=gold)
            sizes["inconsistent" if p==-1 else "ambiguous" if p==-2 else "unique"]+=1
    return {"result":c,"certified_kinds":sizes,"work":perf,"cpu_s":time.process_time()-now,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(),sort_keys=True,indent=2)+"\n")

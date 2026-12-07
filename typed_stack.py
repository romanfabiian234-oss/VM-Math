"""Typed stack baselines: independent counters, explicit stack and latent scalar."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import resource
import time

def independent(seq):
    levels=[0,0,0]
    for t in seq:
        k=abs(t)-1
        levels[k]+=1 if t>0 else -1
        if levels[k]<0:return False
    return levels==[0,0,0]


def explicit(seq):
    x=[]
    for t in seq:
        if t>0:
            x.append(t)
        elif not x or x.pop()!=-t:
            return False
    return not x


def scalar(seq):
    h=0.
    d=0
    for t in seq:
        if t>0:
            h=(h+t)*.25
            d+=1
        else:
            if not d:return False
            m=4.*h
            k=int(m)
            if k!=-t:return False
            h=m-k
            d-=1
    return d==0 and h==0.


def pairs(seed,n,depth):
    r=random.Random(seed)
    for _ in range(n):
        opens=[r.randint(1,3) for i in range(depth)]
        if len(set(opens))==1:
            opens[-1]=1+opens[-1]%3
        close=[-t for t in reversed(opens)]
        yield opens+close,True
        a=r.randrange(len(close))
        b=r.choice([i for i,t in enumerate(close) if t!=close[a]])
        close[a],close[b]=close[b],close[a]
        yield opens+close,False


def audit():
    started=time.process_time()
    metrics={}
    for n,seed in ((10,8182),(24,8146),(26,4167),(27,30103),(52,89831),(96,5201)):
        rows=list(pairs(seed,128,n))
        counts={}
        for mode,fn in (("independent_counters",independent),("scalar_float64",scalar),("explicit_stack",explicit)):
            c=Counter(n=len(rows))
            t=time.perf_counter()
            for seq,g in rows:
                y=fn(seq)
                c["right"]+=int(y==g)
                c["invalid_accepted"]+=int(y and not g)
                c["valid_rejected"]+=int(not y and g)
            counts[mode]={"counts":c,"wall_s":time.perf_counter()-t}
        metrics[n]=counts
    return {"panels":metrics,"cpu_s":time.process_time()-started,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(),indent=2,sort_keys=True)+"\n")

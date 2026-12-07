"""Find the positional-ranking boundary without executing overlong expressions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import resource
import time
import numpy as np


def project(w):
    z=w.copy()
    order=np.argsort(z[:4])
    cut=int(np.argmax(np.diff(z[:4][order])))+1
    sides=[order[:cut],order[cut:]]
    if [set(map(int,s)) for s in sides]!=[{2,3},{0,1}]:
        raise ValueError("unsupported learned grouping")
    for ix in sides:
        z[ix]=z[ix].mean()
    return z


def score(w,opers):
    return [np.float32(w[i]+np.float32(p)*w[4]) for i,p in opers]


def cases(length,seed,n=180):
    r=random.Random(seed)
    for _ in range(n):
        j=r.randrange(1,length-2)
        for ops,answer,tag in (((1,0),1,"same_group"),((3,2),1,"same_group"),
                               ((0,2),0,"different_group"),((3,1),1,"different_group")):
            yield ((ops[0],(j-1)/(length-1)),(ops[1],(j+1)/(length-1))),answer,tag


def run(path):
    t=time.process_time()
    result={}
    with np.load(path,allow_pickle=False) as f:
        for seed in (7,23,41):
            w=f[f"s{seed}_scope"]
            p=project(w)
            stages={}
            for n in (110,320,512,1024,4096):
                rows=list(cases(n,55183+n))
                details={}
                for tag,weight in (("raw",w),("tied",p)):
                    c=Counter()
                    for pairs,answer,kind in rows:
                        vals=score(weight,pairs)
                        got=int(vals[1]>vals[0])
                        c[kind+"_total"]+=1
                        c[kind+"_right"]+=int(got==answer)
                    details[tag]=c
                stages[n]=details
            result[seed]={"panels":stages,"max_same_group_bias":float(max(abs(w[0]-w[1]),abs(w[2]-w[3])))}
    return {"results":result,"cpu_s":time.process_time()-t,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.checkpoint),sort_keys=True,indent=2)+"\n")

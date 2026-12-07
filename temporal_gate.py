"""Frozen temporal weights: confidence versus explicit utterance coverage."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import resource
import time
import numpy as np
from temporal_composition import TRAIN, NEAR, FAR, feat, interval, make, split

KNOWN={q:i for i,p in enumerate(TRAIN) for q in p}
PREFIXES=("strictly ","some time ","just ","only ","immediately ")


def normalize(t,allow_negation):
    neg=t.startswith("not ")
    if neg:
        if not allow_negation:return None
        t=t[4:]
    for p in PREFIXES:
        if t.startswith(p):
            t=t[len(p):]
            break
    if t not in KNOWN:
        return None
    return KNOWN[t]^int(neg)


def model(t,w,b):
    z=feat(t)@w+b
    z-=z.max()
    prob=np.exp(z)
    prob/=prob.sum()
    return int(prob.argmax()),float(prob.max())


def decide(q,n,w,b,mode):
    audit=[]
    for edge,phrase in split(q):
        if mode in ("known","known_and_exact_negation"):
            label=normalize(phrase,mode!="known")
            if label is None:return None
        else:
            label,conf=model(phrase,w,b)
            if mode=="p80" and conf<.80 or mode=="p95" and conf<.95:
                return None
        audit.append((edge,label))
    return interval(n,audit)


def negation(seed,n=4,size=150):
    r=random.Random(seed)
    out=[]
    for _ in range(size):
        edges=[(r.randrange(n),r.randrange(2)) for _ in range(r.choice((2,3,4)))]
        flipped=r.randrange(len(edges))
        phrases=[]
        for j,(i,s) in enumerate(edges):
            if j==flipped:
                phrases.append(f"not {r.choice(TRAIN[1-s])} Event{i}")
            else:
                phrases.append(f"{r.choice(TRAIN[s])} Event{i}")
        out.append((" ; ".join(phrases),interval(n,edges),edges))
    return out


def run(ck):
    t=time.process_time()
    with np.load(ck,allow_pickle=False) as f:w,b=f["7_local_w"],f["7_local_b"]
    result={}
    for label,rows in (("covered",make(4,NEAR,77112,150)),
                       ("uncovered",make(4,FAR,76103,150)),
                       ("negated",negation(81461))):
        counts={}
        for mode in ("forced","p80","p95","known","known_and_exact_negation"):
            c=Counter(n=len(rows))
            for q,g,_ in rows:
                p=decide(q,4,w,b,mode)
                if p is None:c["refused"]+=1
                else:
                    c["right" if p==g else "wrong"]+=1
                    c["wrong_infeasibility"]+=int(p==-1 and g!=-1)
            counts[mode]=c
        result[label]=counts
    return {"panels":result,"cpu_s":time.process_time()-t,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.checkpoint),sort_keys=True,indent=2)+"\n")

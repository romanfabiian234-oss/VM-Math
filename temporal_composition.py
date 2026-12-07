"""Learn local temporal signs and compose a certified interval set."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import resource
import time
import numpy as np

TRAIN=(("before","earlier than","prior to"),("after","later than","following"))
NEAR=(("strictly before","some time earlier than","just prior to"),
      ("only after","strictly later than","immediately following"))
FAR=(("ahead of","in advance of","preceding"),("subsequent to","in the wake of","past"))
PANEL=192
D=160
CONNECT=r"(?: ; | and then | also )"
CLAUSE=re.compile(r"([a-z ]{1,42}) Event([0-7])")


def interval(n,edges):
    # Event e separates slot e from slot e+1; interval bounds have intrinsic order.
    lo,hi=0,n
    for e,sign in edges:
        if not 0<=e<n or sign not in (0,1):
            raise ValueError("unbound or unknown edge")
        if sign==0:hi=min(hi,e)
        else:lo=max(lo,e+1)
    return -1 if lo>hi else lo if lo==hi else -2


def split(text):
    parts=re.split(CONNECT,text)
    if not 1<=len(parts)<=8:
        raise ValueError("query bound")
    out=[]
    for c in parts:
        m=CLAUSE.fullmatch(c)
        if not m:raise ValueError("clause form")
        out.append((int(m[2]),m[1]))
    return out


def feat(text):
    v=np.zeros(D,np.float32)
    for w in re.findall(r"[a-z0-9]+",text.lower()):
        j=int.from_bytes(hashlib.blake2b(w.encode(),digest_size=4).digest(),"little")%D
        v[j]+=1
    return v


def make(n,pool,seed,size,contrast=False):
    r=random.Random(seed)
    items=[]
    for _ in range(size):
        if contrast:
            a,b=r.choice(pool[1]),r.choice(pool[0])
            sep=r.choice((" ; "," and then "," also "))
            reverse=r.choice((0,1))
            for left,right in ((0,1),(1,0)):
                clauses=[f"{a} Event{left}",f"{b} Event{right}"]
                text=sep.join(reversed(clauses) if reverse else clauses)
                edges=((left,1),(right,0))
                items.append((text,interval(n,edges),edges))
        else:
            k=r.randrange(1,n+2)
            edges=tuple((r.randrange(n),r.randrange(2)) for _ in range(k))
            query=r.choice((" ; "," and then "," also ")).join(f"{r.choice(pool[s])} Event{i}" for i,s in edges)
            items.append((query,interval(n,edges),edges))
    return items


def fit(x,y,m,seed):
    W=np.random.default_rng(seed).normal(0,.03,(D,m)).astype(np.float32)
    b=np.zeros(m,np.float32)
    t=time.perf_counter()
    for _ in range(100):
        z=x@W+b
        z-=z.max(axis=1,keepdims=True)
        p=np.exp(z)
        p/=p.sum(axis=1,keepdims=True)
        p[np.arange(len(y)),y]-=1
        p/=len(y)
        W-=.6*(x.T@p+.003*W)
        b-=.6*p.sum(axis=0)
    return W,b,time.perf_counter()-t


def predict(vec,weights):
    w,b=weights
    return int(np.argmax(vec@w+b))


def classify(data,n,local,joint):
    summary={k:Counter(n=len(data)) for k in ("local_then_check","explicit_edge_oracle")}
    if n==2:summary["global_bag"]=Counter(n=len(data))
    for q,gold,exact in data:
        es=split(q)
        local_edges=[(i,predict(feat(t),local)) for i,t in es]
        outcomes={"local_then_check":interval(n,local_edges),"explicit_edge_oracle":interval(n,exact)}
        if n==2:outcomes["global_bag"]=predict(feat(q),joint)-2
        for k,p in outcomes.items():
            c=summary[k]
            c["right"]+=int(p==gold)
            c["inconsistent_total"]+=int(gold==-1)
            c["inconsistent_correct"]+=int(p==gold==-1)
            c["ambiguous_total"]+=int(gold==-2)
            c["ambiguous_correct"]+=int(p==gold==-2)
    return summary


def run(out,ck):
    start=time.process_time()
    train=make(2,TRAIN,241,480)
    phrase_and_sign=[(phrase,sign) for q,_,es in train for (_,phrase),(_,sign) in zip(split(q),es,strict=True)]
    lX=np.array([feat(q) for q,_ in phrase_and_sign])
    lY=np.array([y for _,y in phrase_and_sign])
    jX=np.array([feat(q) for q,_,_ in train])
    jY=np.array([y+2 for _,y,_ in train])
    panels={
        "near_order":(2,make(2,NEAR,578,PANEL)),
        "same_bag_opposite":(2,make(2,NEAR,692,32,True)),
        "longer_near":(5,make(5,NEAR,776,PANEL)),
        "longer_far":(5,make(5,FAR,813,PANEL)),
    }
    w={}
    times={}
    for seed in (7,23,41):
        for mode,(x,y,size) in {"local":(lX,lY,2),"joint":(jX,jY,5)}.items():
            W,b,wall=fit(x,y,size,seed)
            w[f"{seed}_{mode}_w"]=W
            w[f"{seed}_{mode}_b"]=b
            times[f"{seed}_{mode}"]=wall
    np.savez_compressed(ck,**w)
    result={}
    with np.load(ck,allow_pickle=False) as f:
        for seed in (7,23,41):
            l=(f[f"{seed}_local_w"],f[f"{seed}_local_b"])
            j=(f[f"{seed}_joint_w"],f[f"{seed}_joint_b"])
            result[seed]={name:classify(data,n,l,j) for name,(n,data) in panels.items()}
    out.write_text(json.dumps({"panels":result,"train_rows":len(train),"local_rows":len(lY),"train_wall_s":times,
        "cpu_s":time.process_time()-start,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)

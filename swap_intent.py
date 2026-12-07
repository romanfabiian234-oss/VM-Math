"""Learn action polarity before exact state updates, with same-word contrasts."""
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

D=192
TRAIN=(
 ("decided to swap rather than wait","chose to trade rather than pause","exchanged their cards","did swap their badges","swapped before leaving"),
 ("decided to wait rather than swap","chose to pause rather than trade","did not exchange their cards","did not swap their badges","talked before leaving"))
NEAR=(
 ("quietly decided to swap rather than wait","then chose to trade rather than pause","exchanged their tokens after lunch","did swap the cards"),
 ("quietly decided to wait rather than swap","then chose to pause rather than trade","did not exchange their tokens after lunch","did not swap the cards"))
FAR=(
 ("relinquished their own token and received the other's","each ended up holding the other's card","actually made the proposed exchange"),
 ("planned an exchange but kept their own tokens","held onto their original card despite discussing a swap","merely proposed the exchange"))


def vector(q,ordered):
    t=re.findall("[a-z]+",q)
    c=t+([" ".join(p) for p in zip(t,t[1:])] if ordered else [])
    out=np.zeros(D,np.float32)
    for x in c:
        i=int.from_bytes(hashlib.blake2b(x.encode(),digest_size=4).digest(),"little")%D
        out[i]+=1
    return out


def data(seed,n,pools,horizon):
    r=random.Random(seed)
    return [[(*r.sample(range(7),2),k,r.choice(pools[0 if k else 1]))
             for _ in range(horizon) for k in (bool(r.randrange(2)),)] for _ in range(n)]


def fit(data,mode,seed):
    x=np.array([vector(q,mode) for row in data for a,b,y,q in row])
    y=np.array([y for row in data for a,b,y,q in row],np.float32)
    w=np.random.default_rng(seed).normal(0,.02,D).astype(np.float32)
    start=time.perf_counter()
    for _ in range(100):
        p=1/(1+np.exp(-np.clip(x@w,-25,25)))
        w-=.6*((x.T@(p-y))/len(y)+.003*w)
    return w,time.perf_counter()-start


def keyword(q):
    return bool(re.search(r"\b(?:swap|swapped|trade|exchange|exchanged)\b",q))


def measure(data,mode,w):
    actor=Counter(episodes=len(data))
    for row in data:
        base=list(range(7))
        got=list(range(7))
        for a,b,y,q in row:
            pred=keyword(q) if mode=="keyword" else bool(vector(q,mode=="bigram")@w>=0)
            actor["events"]+=1
            actor["events_right"]+=int(pred==y)
            actor["false_updates"]+=int(pred and not y)
            actor["missed_updates"]+=int(not pred and y)
            if y:base[a],base[b]=base[b],base[a]
            if pred:got[a],got[b]=got[b],got[a]
        actor["exact_final_state"]+=int(base==got)
    return actor


def run(out,ck):
    start=time.process_time()
    train=data(814511,360,TRAIN,4)
    panels={"near":data(48841,160,NEAR,7),"far":data(947151,160,FAR,7)}
    result={}
    state={}
    for seed in (7,23,41):
        for label in ("bag","bigram"):
            w,t=fit(train,label=="bigram",seed)
            name=f"s{seed}_{label}"
            state[name]=w
            result[name]={"train_wall_s":t}
    np.savez_compressed(ck,**state)
    with np.load(ck,allow_pickle=False) as f:
        for k,v in result.items():
            v["panels"]={n:measure(x,k.split("_")[-1],f[k]) for n,x in panels.items()}
    out.write_text(json.dumps({"results":result,"keyword":{n:measure(x,"keyword",None) for n,x in panels.items()},
          "cpu_s":time.process_time()-start,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},
        sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)

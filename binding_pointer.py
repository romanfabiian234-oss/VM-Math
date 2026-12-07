"""Compare learned variable lookup with and without causal identity gates."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import resource
import time
import numpy as np

ALPH="abcdefghijklmnop"
MODES=("flat","soft","mask")
W=2*len(ALPH)+4


def cases(seed,count,widths,names,missing=False):
    r=random.Random(seed)
    rows=[]
    for i in range(count):
        n=widths[i%len(widths)]
        keys=[r.choice(names) for _ in range(n)]
        vals=r.sample(range(1000,9000),n)
        stop=r.randrange(1,n+1)
        if missing:
            absent=[a for a in names if a not in keys[:stop]]
            if not absent:
                absent=["p"] if "p" not in keys[:stop] else ["o"]
                if absent[0] in keys[:stop]:
                    continue
            q=r.choice(absent)
            target=None
        else:
            q=r.choice(keys[:stop])
            target=max(j for j,k in enumerate(keys[:stop]) if k==q)
        rows.append((keys,vals,stop,q,target))
    return rows


def feat(key,query,i,n,stop,mode):
    x=np.zeros(W,np.float32)
    x[ALPH.index(key)]=1
    x[len(ALPH)+ALPH.index(query)]=1
    x[-4]=i/max(1,n-1)
    x[-3]=(i-stop)/n
    if mode=="soft":
        x[-2]=key==query
        x[-1]=i<stop
    if mode=="mask":
        x[:2*len(ALPH)]=0
        x[-3:]=0
    return x


def candidates(row,mode):
    keys,values,stop,query,target=row
    out=[]
    for i,key in enumerate(keys):
        if mode!="mask" or (key==query and i<stop):
            out.append((i,feat(key,query,i,len(keys),stop,mode)))
    return out


def train(rows,mode,seed):
    X=[]
    for row in rows:
        g=row[-1]
        a=candidates(row,mode)
        pos=next(v for i,v in a if i==g)
        X.extend(pos-v for i,v in a if i!=g)
    X=np.array(X,np.float32)
    w=np.random.default_rng(seed).normal(0,.1,W).astype(np.float32)
    t=time.perf_counter()
    for _ in range(180):
        l=np.clip(X@w,-25,25)
        w+=.9*((X.T@(1/(1+np.exp(l))))/len(X)-.001*w)
    return w,time.perf_counter()-t


def choose(row,w,mode):
    opts=candidates(row,mode)
    return None if not opts else max(opts,key=lambda kv:float(kv[1]@w))[0]


def score(rows,w,mode):
    c=Counter(n=len(rows))
    for row in rows:
        g=row[-1]
        keys,_,stop,q,_=row
        label=choose(row,w,mode)
        if label is None:
            c["right_refusal" if g is None else "lost_known"]+=1
        elif label==g:
            c["right_binding"]+=1
        else:
            c["wrong_binding"]+=1
            c["future_reference"]+=int(label>=stop)
            c["incorrect_key"]+=int(keys[label]!=q)
            c["missing_accepted"]+=int(g is None)
    return c


def run(out,ck):
    t=time.process_time()
    rows=cases(4821,720,(3,4,5,6),"abcdef")
    panels={"familiar":cases(9149,240,(3,4,5,6),"abcdef"),
            "new_keys_long":cases(55126,240,(12,16,20),"ghijklmn"),
            "missing_or_future":cases(99172,240,(5,12,20),"abcdefgop",True)}
    result={}
    weights={}
    for seed in (7,23,41):
        for mode in MODES:
            w,s=train(rows,mode,seed)
            label=f"s{seed}_{mode}"
            weights[label]=w
            result[label]={"train_wall_s":s}
    np.savez_compressed(ck,**weights)
    with np.load(ck,allow_pickle=False) as f:
        for key,d in result.items():
            mode=key.split("_")[-1]
            d["monotone_latest_certificate"]=(bool(f[key][-4]>0) if mode=="mask" else None)
            d["panels"]={k:score(x,f[key],mode) for k,x in panels.items()}
    out.write_text(json.dumps({"models":result,"training_rows":len(rows),"cpu_s":time.process_time()-t,
        "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)

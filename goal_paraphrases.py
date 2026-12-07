"""Scratch temporal goal routing checked on held-out paraphrase families."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time
import resource
import numpy as np

# Each cell is a paraphrase group; semantically different groups at test are not used for fitting.
TRAIN=(
 ("opening inventory|initial balance|start count|before the first movement",
  "what started in stock|starting stock before any transfer|amount at the beginning|prior to any move",
  "initial units on hand|opening amount recorded|inventory at start|value at first count"),
 ("after the delivery|once the arrivals are added|before outgoing loads leave|between receipt and dispatch",
  "immediately after receiving|just before shipping|quantity when the incoming delivery is done|after new stock comes in",
  "stock after inward shipments|balance before outward shipments|right after additions|at the midpoint after receipt"),
 ("closing inventory|final balance|remaining after shipping|after all movements",
  "quantity left at the end|count everything still here at closing|amount after dispatch|once all outbound loads leave",
  "balance at the last count|inventory at end of the day|units still on hand after shipping|closing amount recorded"))
DEV=(
 ("record before any movement|initial figure in the register",),
 ("amount just after receipt|before dispatch, give stock",),
 ("report the final figure once all shipments leave|how much is left at closing",))
TEST=(
 ("what was on hand at the beginning|inventory before any change",
  "original amount at daybreak|before the day got going, what quantity existed",
  "what figure predates all activity|what did they own before anything happened"),
 ("after inward loads but before dispatch|what balance does the completed delivery give",
  "how much stood there when incoming work ended and outgoing work had not begun|amount between inbound and outbound work",
  "what quantity was there when only the arrivals had occurred|how many units at the halfway point"),
 ("balance when all outward shipments have gone|how many left after the final dispatch",
  "how much survived every stock movement|count what remains when operations finish",
  "what quantity was still held after the day was over|report the stock after every change finished"))
# Hard contrasts share terms, but the relative boundary changes.
HARD=(
 ("before the delivery and before dispatch|before items come in and before they go out",),
 ("after the delivery and before dispatch|after items come in, before they go out",),
 ("after the delivery and after dispatch|after items come in and after they go out",))

def encode(s):
    w=re.findall("[a-z]+",s.lower())
    v=np.zeros(256,np.float32)
    for f in w+[a+" "+b for a,b in zip(w,w[1:])]:
        i=int.from_bytes(hashlib.blake2b(f.encode(),digest_size=4).digest(),"little")%256
        v[i]=1
    return v


def extract(groups):
    rows=[(t,g,q) for t,fs in enumerate(groups) for g,chunk in enumerate(fs) for q in chunk.split("|")]
    x=np.array([encode(q) for t,g,q in rows])
    y=np.array([t for t,g,q in rows])
    return rows,x,y


def fit(groups,seed,pairing):
    rows,x,y=extract(groups)
    rng=np.random.default_rng(seed)
    W=rng.normal(0,.05,(x.shape[1],12)).astype(np.float32)
    V=rng.normal(0,.05,(12,3)).astype(np.float32)
    b=np.zeros(3,np.float32)
    Y=np.eye(3,dtype=np.float32)[y]
    start=time.perf_counter()
    for _ in range(220):
        H=np.tanh(x@W)
        z=H@V+b
        z-=z.max(1,keepdims=True)
        p=np.exp(z)
        d=(p/p.sum(1,keepdims=True)-Y)/len(x)
        dh=d@V.T
        if pairing:
            # A different wording with same goal as positive; same surface genre, another goal as negative.
            pos=np.array([rng.choice([j for j,row in enumerate(rows) if row[0]==t and row[1]!=g])
                          for t,g,q in rows])
            neg=np.array([rng.choice([j for j,row in enumerate(rows) if row[0]!=t and row[1]==g])
                          for t,g,q in rows])
            hd=H-H[pos]
            nd=H-H[neg]
            active=(np.sum(nd*nd,axis=1)<.65)[:,None]
            e=.18/len(x)
            dh+=2*e*(hd-nd*active)
            np.add.at(dh,pos,-2*e*hd)
            np.add.at(dh,neg,2*e*nd*active)
        W-=.55*(x.T@(dh*(1-H*H))+.0007*W)
        V-=.55*(H.T@d+.0007*V)
        b-=.55*d.sum(0)
    return (W,V,b),time.perf_counter()-start


def metrics(groups, bank):
    rows,x,y=extract(groups)
    W,V,b=bank
    p=np.argmax(np.tanh(x@W)@V+b,axis=1)
    same=[(i,j) for i in range(len(y)) for j in range(i+1,len(y)) if y[i]==y[j]]
    cross=[(i,j) for i in range(len(y)) for j in range(i+1,len(y)) if y[i]!=y[j] and rows[i][1]==rows[j][1]]
    return {"n":len(y),"right":int((y==p).sum()),
            "same_total":len(same),"same_both_right":int(sum(y[i]==p[i] and y[j]==p[j] for i,j in same)),
            "contrast_total":len(cross),"contrast_both_right":int(sum(y[i]==p[i] and y[j]==p[j] for i,j in cross)),
            "contrast_collapsed":int(sum(p[i]==p[j] for i,j in cross)),
            "confusion":Counter(f"{a}->{b}" for a,b in zip(y,p,strict=True))}


def run(out, weights):
    start=time.process_time()
    arrays={}
    res={}
    for seed in (7,23,41):
        for pairing in (False, True):
            prefix=f"s{seed}_{'pairs' if pairing else 'ce'}"
            bank,wall=fit(TRAIN,seed,pairing)
            for name,a in zip(("W","V","b"),bank,strict=True):
                arrays[prefix+"_"+name]=a
            res[prefix]={"train_wall_s":wall}
    np.savez_compressed(weights,**arrays)
    with np.load(weights,allow_pickle=False) as z:
        for key,v in res.items():
            bank=[z[key+"_"+x] for x in ("W","V","b")]
            for name,split in (("dev",DEV),("test",TEST),("hard",HARD)):
                v[name]=metrics(split,bank)
    out.write_text(json.dumps({"runs":res,"train_n":len(extract(TRAIN)[2]),"cpu_s":time.process_time()-start,
       "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)

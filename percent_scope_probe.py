"""Controlled held-out language probe: what quantity is the percentage of?"""
from collections import Counter
from fractions import Fraction as Q
import json
import re
from random import Random
from pathlib import Path
from time import perf_counter,process_time
import numpy as np
from percent_chain import solve


FIT = (("they used the original balance as the base","they used the current balance as the base"),
       ("the reference was the opening amount","the reference was the latest amount"),
       ("this rate was applied to the initial level","this rate was applied to the updated level"))
HELD = {
    "new_order":("as the base they kept the original amount","as the base they kept the current amount"),
    "opposite_distractor":("the previous note says current; as the base they kept the original amount",
                           "the previous note says original; as the base they kept the current amount"),
    "unseen_synonyms":("the percentage was figured from the pre-change baseline",
                       "the percentage was figured from the running subtotal"),
    "negated_report":("it was not confirmed that they used the original balance as the base",
                      "it was not confirmed that they used the current balance as the base"),
}
DEV = (("for the base they chose the initial balance","for the base they chose the updated balance"),
       ("the earlier note says opening; the reference was the latest balance",
        "the earlier note says latest; the reference was the opening balance"))
TOK = re.compile(r"[a-z]+")
BASES=("initial","current")
KNOWN_INITIAL={"original","opening","initial"}
KNOWN_CURRENT={"current","latest","updated"}
ABSTAIN=("not confirmed","unclear","not stated","uncertain")


def focus(s):
    return s.rsplit(";",1)[-1].strip()


def features(s,mode):
    sy=focus(s) if mode=="local" else s
    return Counter(["bias",*TOK.findall(sy)])


def fit(rows,mode,seed):
    fs=[features(s,mode) for s,y in rows]
    vocab=sorted({x for o in fs for x in o})
    x=np.asarray([[f[k] for k in vocab] for f in fs])
    y=np.array([t for _,t in rows])
    w=np.random.default_rng(seed).normal(0,.03,len(vocab))
    t=perf_counter()
    for _ in range(170):
        p=1/(1+np.exp(-np.clip(x@w,-40,40)))
        w-=.50*(x.T@(p-y)/len(x)+.008*w)
    return dict(zip(vocab,w.tolist())),perf_counter()-t


def score(s,w,mode):
    return sum(w.get(k,0)*c for k,c in features(s,mode).items())


def gate(s):
    if any(word in s for word in ABSTAIN):
        return "either"
    words=set(TOK.findall(focus(s)))
    a,b=bool(words&KNOWN_INITIAL),bool(words&KNOWN_CURRENT)
    return BASES[b] if a!=b else "either"


def utter(clause,idx,rate):
    heads=("we decreased by 15 percent; the next change was ",
           "after a 15 percent decrease they added ",
           "following an initial 15 percent decrease came a rise of ")
    return heads[idx%len(heads)]+str(rate)+" percent, "+clause


def run(*,save=None):
    begin=process_time()
    split=Random(54379)
    train=[(utter(p[i],j,split.randrange(1,60)),i)
           for j in range(108) for p in FIT for i in (0,1)]
    dev=[(utter(p[i],j,split.randrange(1,60)),1-i if g==1 else i)
         for j in range(18) for g,p in enumerate(DEV) for i in (0,1)]
    panels={}
    for name,pair in HELD.items():
        gen=Random(301813+sum(map(ord,name)))
        panels[name]=[(utter(pair[i],j,r),a,r,"either" if name=="negated_report" else BASES[i],i)
                      for j,(r,a) in enumerate((gen.randrange(3,43),gen.randrange(20,1000)) for _ in range(45))
                      for i in (0,1)]
    out={}
    seconds=0
    weights={}
    for seed in (3,13,29):
        model={}
        for mode in ("whole","local"):
            w,t=fit(train,mode,seed)
            seconds+=t
            # Equal-cost sign classification, dev is diagnostic only.
            model[mode]=(w,sum(int(score(s,w,mode)>0)==i for s,i in dev))
        records={}
        for group,rows in panels.items():
            bank={}
            for mode in ("whole","local","guard","always_current"):
                metrics=Counter()
                outcomes=[]
                for s,a,r,b,i in rows:
                    if mode=="guard":
                        pred=gate(s)
                    elif mode=="always_current":
                        pred="current"
                    else:
                        pred=BASES[score(s,model[mode][0],mode)>0]
                    c=((-15,"current"),(r,pred))
                    res=solve(c,a)
                    target=(Q(a)*(Q(85,100)+Q(r,100)),Q(a)*Q(85,100)*(1+Q(r,100)))
                    answer=tuple(sorted(target)) if b=="either" else (target[i],)
                    right=res.values==answer
                    outcomes.append(right)
                    if right:
                        metrics["correct_sets"]+=1
                    elif res.status=="proved":
                        metrics["wrong_single"]+=1
                    else:
                        metrics["unresolved_set"]+=1
                metrics["pairs_fully_right"]=sum(x and y for x,y in zip(outcomes[::2],outcomes[1::2]))
                bank[mode]=metrics
            records[group]=bank
        weights[seed]={k:w for k,(w,_) in model.items()}
        out[seed]=dict(development_size=len(dev),development_right={k:n for k,(_,n) in model.items()},
                       test=records)
    if save is not None:
        Path(save).write_text(json.dumps(weights,sort_keys=True,separators=(",",":"))+"\n")
    return dict(train_size=len(train),test_rows_per_group=90,seeds=out,fit_wall_s=seconds,
                cpu_seconds=process_time()-begin)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights")
    print(json.dumps(run(save=parser.parse_args().weights),indent=2))

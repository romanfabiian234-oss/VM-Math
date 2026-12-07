"""Test explicit role polarity rather than opaque confidence for scope contrasts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import resource
import time

import numpy as np
from train import atomic_npz

POSITIVE={'confirmed':0,'verified':0,'observed':0,'measured':0,
          'asked':1,'requested':1,'targeted':1,'sought':1}
TERMINATORS={'!',',',';','.',':','but','yet'}
INV={'not','neither','nor'}
ALTERNATE={('rather','than'),('instead','of')}
FRAMES={
    'train':(
        ('{f} is confirmed, not requested.','{f} is requested, not confirmed.','{f} is neither confirmed nor requested.'),
        ('{f} was measured; not asked.','{f} was asked; not measured.','{f} was not asked; not measured.'),
        ('{f} was not requested, but observed.','{f} was not observed, but requested.','{f} was neither observed nor requested.'),
    ),
    'order':(
        ('{f} remains verified rather than requested.','{f} remains requested rather than verified.','{f} is not verified, yet not requested.'),
        ('{f}: not sought, but observed.','{f}: not observed, but sought.','{f}: not observed, yet not sought.'),
        ('{f}: measured instead of targeted.','{f}: targeted instead of measured.','{f}: neither targeted nor measured.'),
    ),
    'remote':(
        ('Contrary to the draft, {f} was taken as settled.','Contrary to the draft, {f} is what we need to work out.','Contrary to the draft, put {f} outside the calculation.'),
        ('The inspector signed off on {f}.','The reader needs the value of {f}.','The entry for {f} has no bearing on the question.'),
        ('Treat {f} as a given.','Produce the true {f} as your answer.','Set the pencilled {f} aside.'),
    ),
    'adversarial':(
        ('{f} was allegedly confirmed, not requested.','{f} might be requested, not confirmed.','{f} was neither confirmed nor requested after a purported offer.'),
        ('{f} is not only verified but requested.','{f} was quoted as "measured" by the draft.','{f} could be observed rather than requested.'),
        ('It is not certain whether {f} was confirmed.','{f} is a synonym for "requested".','{f} was excluded before it was verified elsewhere.'),
    )
}


def tokenize(text):
    return re.findall(r"[a-z]+|[!,;.:]",text.lower())


def role_signals(text, scoped):
    t=tokenize(text)
    values=np.zeros(7,np.float32)
    neg=False
    for i,w in enumerate(t):
        if w in TERMINATORS:
            neg=False
        if w in INV or tuple(t[i:i+2]) in ALTERNATE:
            neg=True
        if w in POSITIVE:
            pos=POSITIVE[w]
            values[pos*2+(1 if scoped and neg else 0)]+=1
            values[4+pos]+=1
    values[6]=1
    return values


def panel(mode,count,seed):
    r=random.Random(seed)
    alias=('count','mass','charge','volume','postage','space')
    frames=FRAMES[mode]
    return [(words.format(f=r.choice(alias)),role if mode!='adversarial' else None)
            for i in range(count) for role,words in enumerate(frames[i%len(frames)])]


def train(rows,scoped,seed):
    w=np.random.default_rng(seed).normal(0,.01,(7,3)).astype(np.float32)
    x=np.array([role_signals(t,scoped) for t,_ in rows])
    y=np.array([g for _,g in rows])
    t=time.perf_counter()
    for _ in range(180):
        z=x@w
        p=np.exp(z-z.max(axis=1,keepdims=True))
        p/=p.sum(axis=1,keepdims=True)
        p[np.arange(len(y)),y]-=1
        w-=.45*(x.T@p/len(y)+.002*w)
    return w,time.perf_counter()-t


def evaluate(rows,w,scoped,cut=None):
    scores=Counter(total=len(rows),attempts=0,right=0,wrong=0,unsupported_accepted=0)
    for t,y in rows:
        x=role_signals(t,scoped)
        if cut=='seen_both' and (x[4]*x[5]==0):
            continue
        scores['attempts']+=1
        outcome=int(np.argmax(x@w))
        if y is None:
            scores['unsupported_accepted']+=1
        else:
            scores['right']+=outcome==y
            scores['wrong']+=outcome!=y
    return dict(scores)


def run(out,weights):
    wall,cpu=time.perf_counter(),time.process_time()
    results={}
    state={}
    training=panel('train',144,131161)
    tests={n:panel(n,90,841140+i*529) for i,n in enumerate(FRAMES) if n!='train'}
    for seed in (7,23,47):
        for scoped in (False,True):
            key=f'{"scoped" if scoped else "flat"}_{seed}'
            w,tr=train(training,scoped,seed)
            state[key]=w
            results[key]={'train_wall_s':tr,
                          'forced':{n:evaluate(x,w,scoped) for n,x in tests.items()},
                          'vocab_gate':{n:evaluate(x,w,scoped,'seen_both') for n,x in tests.items()}}
    atomic_npz(weights,state)
    out.write_text(json.dumps(dict(results=results,cpu_s=time.process_time()-cpu,
           wall_s=time.perf_counter()-wall,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
           sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)

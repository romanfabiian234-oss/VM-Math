"""Matched counterfactual supervision for arithmetic target vs delta ambiguity."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import resource
from time import perf_counter,process_time

import numpy as np

from program_local import Episode,encode,execute,oracle,panels
from train import atomic_npz

TRAIN_VARIANTS=(
 ('Bring {f} up by {x}.','Bring {f} down by {x}.','Scale {f} up {x} fold.','Scale {f} down {x} fold.','Bring {f} up to {x}.'),
 ('Increase {f} by precisely {x}.','Decrease {f} by precisely {x}.','Multiply the old {f} by {x}.','Divide the old {f} by {x}.','Decrease {f} to precisely {x}.'),
 ('Add {x} to the ledger {f}.','Remove {x} from the ledger {f}.','Make the old {f} {x} times larger.','Make the old {f} {x} times smaller.','Assign {x} to the ledger {f}.'),
)
HOLDOUT=(
 ('Bump {f} up by {x}.','Bring {f} down by exactly {x}.','Scale the old {f} up {x} fold.','Scale the old {f} down {x} fold.','Bump {f} up to {x}.'),
 ('Take {f} up by {x}.','Take {f} down by {x}.','Multiply the existing {f} by {x}.','Divide the existing {f} by {x}.','Take {f} down to {x}.'),
 ('Put {x} more into {f}.','Withdraw {x} from {f}.','Use {x} times the old {f}.','Split {f} equally into {x} portions.','Put the value {x} into {f}.'),
)
EXTRA=14


def feature(text,name,roles):
    v=encode(text,name,True)
    out=np.zeros(EXTRA,np.float32)
    if not roles:
        return np.concatenate((v,out))
    tok=re.findall(r"[a-z]+|\d+",text.lower())
    num=next(i for i,w in enumerate(tok) if w.isdigit())
    field=tok.index(name)
    # Separate a connector to a numeric target from a connector to the ledger.
    def close(i,word):
        return word in tok[max(0,i-3):i]
    out[:]=(close(num,'to') and field<num,close(field,'to') and num<field,close(num,'by'),
            close(field,'from'),close(field,'into'),'up' in tok,'down' in tok,
            any(x in tok for x in ('add','plus')),any(x in tok for x in ('subtract','minus','remove')),
            any(x in tok for x in ('multiply','times')),any(x in tok for x in ('divide','split','share')),
            'fold' in tok,any(x in tok for x in ('set','assign','replace')),field<num)
    return np.concatenate((v,out*2))


def recast(episodes,templates):
    for i,c in enumerate(episodes):
        moves=[]
        for j,(_,name,field,k,op) in enumerate(c.moves):
            phrase=templates[(i+5*j)%len(templates)][op].format(f=name,x=k)
            moves.append((phrase,name,field,k,op))
        yield Episode(c.start,tuple(moves),c.query)


def vectors(cases,roles):
    x=np.array([feature(t,n,roles) for c in cases for t,n,*_ in c.moves])
    gold=np.array([op for c in cases for *_,op in c.moves])
    return x,gold


def learn(rows,roles,seed):
    x,y=vectors(rows,roles)
    w=np.random.default_rng(seed).normal(0,.012,(x.shape[1],5)).astype(np.float32)
    t=perf_counter()
    for _ in range(170):
        a=x@w
        p=np.exp(a-a.max(axis=1,keepdims=True))
        p/=p.sum(axis=1,keepdims=True)
        p[np.arange(len(y)),y]-=1
        w-=.27*(x.T@p/len(y)+.004*w)
    return w,perf_counter()-t


def assess(cases,roles,w,unknown=False):
    x,y=vectors(cases,roles)
    pred=np.argmax(x@w,axis=1)
    n=Counter(cases=len(cases),events=len(y),correct_events=0,complete_programs=0,
              answers=0,wrong_final=0,forced_unsupported=0)
    j=0
    for c in cases:
        p=pred[j:j+len(c.moves)]
        a=y[j:j+len(c.moves)]
        j+=len(c.moves)
        if unknown:
            n['forced_unsupported']+=len(c.moves)
            continue
        n['correct_events']+=int(np.count_nonzero(p==a))
        n['complete_programs']+=bool(np.all(p==a))
        ref=oracle(c.start,c.moves)
        result=execute(c.start,c.moves,p)
        n['answers']+=ref[c.query]==result[c.query]
        n['wrong_final']+=ref[c.query]!=result[c.query]
    return dict(n)


def run(out,weights):
    wall,cpu=perf_counter(),process_time()
    plain=list(panels('train',720,1958211,3))
    base_new=list(panels('train',360,751665,3))
    matched={'ordinary':plain+base_new,'counterfactual':plain+list(recast(base_new,TRAIN_VARIANTS))}
    tests={
        'diagnostic_contrast':list(panels('contrast',180,182923,7)),
        'new_counterfactual':list(recast(panels('near',180,491926,7),HOLDOUT)),
        'new_distant':list(panels('far',180,392917,7)),
        'unsupported':list(panels('unknown',180,21262,4))
    }
    res={}
    state={}
    for variant,c in matched.items():
        for roles in (False,True):
            for seed in (7,23,47):
                key=f'{variant}_{int(roles)}_{seed}'
                w,t=learn(c,roles,seed)
                state[key]=w
                res[key]=dict(train_wall_s=t,
                      panels={n:assess(x,roles,w,n=='unsupported') for n,x in tests.items()})
    atomic_npz(weights,state)
    out.write_text(json.dumps(dict(results=res,cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,
                               peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
                               indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)

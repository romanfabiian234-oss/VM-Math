"""Learn local arithmetic operator selection and test exact composition at new depths."""
import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q
from hashlib import blake2s
import json
from pathlib import Path
import random
import re
import resource
from time import perf_counter, process_time

import numpy as np

from train import atomic_npz

DIM=196
OPERATIONS=('add','subtract','multiply','divide','assign')
FRAMES={
 'train':(
   ('Increase {f} by {x}.','Decrease {f} by {x}.','Multiply {f} by {x}.','Divide {f} by {x}.','Set {f} to {x}.'),
   ('Add {x} to {f}.','Take {x} from {f}.','Make {f} {x} times as large.','Share {f} across {x} equal groups.','Replace {f} with {x}.'),
   ('Raise {f} by {x}.','Lower {f} by {x}.','Scale {f} up by a factor of {x}.','Scale {f} down by a factor of {x}.','Change {f} to {x}.'),
 ),
 'near':(
   ('Now increase {f} by {x}.','Now decrease {f} by {x}.','Now multiply {f} by {x}.','Now divide {f} by {x}.','Now set {f} to {x}.'),
   ('Add exactly {x} to {f}.','Take exactly {x} from {f}.','Make {f} exactly {x} times as large.','Share {f} across {x} groups of equal size.','Replace the value of {f} with {x}.'),
 ),
 'contrast':(
   ('Raise the value of {f} by {x}.','Lower the value of {f} by {x}.','Change {f} by multiplying by {x}.','Change {f} by dividing by {x}.','Raise the value of {f} to {x}.'),
   ('Change {f} by adding {x}.','Change {f} by subtracting {x}.','Scale the value of {f} up by {x}.','Scale the value of {f} down by {x}.','Change {f} to exactly {x}.'),
 ),
 'far':(
   ('Give {f} {x} extra units.','Remove {x} units from {f}.','Take {x} copies of the amount in {f}.','Use one part of a {x}-way equal split of {f}.','Discard the old entry of {f}; the new entry is {x}.'),
   ('Credit {f} with a further {x}.','Withdraw {x} from {f}.','Use {x} identical batches of {f}.','Use a fraction of 1 in {x} of {f}.','Use {x}, regardless of the previous amount of {f}.'),
 ),
 'unknown':(
   ('Perhaps {f} may go up by {x}.','An increase of {x} was proposed for {f}.','We discussed changing {f} by a factor of {x}.','The memo asks whether {f} divides by {x}.','Do not set {f} to {x}.'),
 )
}
NAMES={
 'train':('luna','sol','mira'),
 'near':('nova','lira','orion'),
 'contrast':('tauri','lyra','vega'),
 'far':('mars','calla','rigel'),
 'unknown':('andre','tala','zeno')
}


@dataclass(frozen=True)
class Episode:
    start:tuple
    moves:tuple
    query:int


def panels(mode,count,seed,horizon):
    r=random.Random(seed)
    for i in range(count):
        names=NAMES[mode]
        moves=[]
        for j in range(horizon):
            field=r.randrange(3)
            op=r.randrange(5)
            k=r.randrange(2,10)
            option=FRAMES[mode][r.randrange(len(FRAMES[mode]))][op]
            moves.append((option.format(f=names[field],x=k),names[field],field,k,op))
        yield Episode(tuple(r.randrange(1,30) for _ in names),tuple(moves),r.randrange(3))


def encode(text,name,ordered):
    atoms=re.findall(r"[a-z]+|[0-9]+", text.lower())
    words=[('FIELD' if w==name else 'NUM' if w.isdigit() else w) for w in atoms]
    if ordered:
        words+=[' '.join(k) for k in zip(words,words[1:])]
    f=np.zeros(DIM,np.float32)
    for w in words:
        j=int.from_bytes(blake2s(w.encode(),digest_size=4).digest(),'little')%DIM
        f[j]+=1
    return f


def arrays(rows,mode):
    tensors=[np.array([encode(t,n,mode!='local_bow') for t,n,*_ in e.moves]) for e in rows]
    if mode=='pooled':
        tensors=[np.repeat(np.mean(t,axis=0)[None,:],len(t),axis=0) for t in tensors]
    return np.vstack(tensors),np.array([a[4] for e in rows for a in e.moves])


def train(rows,mode,seed):
    x,y=arrays(rows,mode)
    w=np.random.default_rng(seed).normal(0,.015,(DIM,5)).astype(np.float32)
    before=perf_counter()
    for _ in range(170):
        logits=x@w
        prob=np.exp(logits-logits.max(axis=1,keepdims=True))
        prob/=prob.sum(axis=1,keepdims=True)
        prob[np.arange(len(y)),y]-=1
        w-=.32*(x.T@prob/len(y)+.004*w)
    return w,perf_counter()-before


def execute(start, moves, ops):
    result=list(map(Q,start))
    for (_,_,target,num,_),op in zip(moves,ops,strict=True):
        k=Q(num)
        v=result[target]
        if op==0:result[target]=v+k
        elif op==1:result[target]=v-k
        elif op==2:result[target]=v*k
        elif op==3:result[target]=v/k
        elif op==4:result[target]=k
        else:raise ValueError('invalid op')
    return tuple(result)


def oracle(start,moves):
    # Reverse track each queried slot with affine composition rather than
    # using the forward interpreter's updates.
    final=[]
    for i,start_value in enumerate(start):
        a,b=Q(1),Q(0)
        for _,_,field,num,op in reversed(moves):
            if field!=i:
                continue
            if op in (0,1):
                b+=a*(num if op==0 else -num)
            elif op in (2,3):
                a*=num if op==2 else Q(1,num)
            else:
                b+=a*num
                a=Q(0)
                break
        final.append(a*start_value+b)
    return tuple(final)


def score(rows,mode,weights,unknown=False):
    x,y=arrays(rows,mode)
    pred=np.argmax(x@weights,axis=1)
    cur=0
    s=Counter(cases=len(rows),events=len(y),correct_events=0,program=0,all_slots=0,
              query=0,forced_unsupported=0)
    for c in rows:
        n=len(c.moves)
        got=pred[cur:cur+n]
        gold=y[cur:cur+n]
        cur+=n
        if unknown:
            s['forced_unsupported']+=n
        else:
            s['correct_events']+=int(np.count_nonzero(got==gold))
            s['program']+=bool(np.all(got==gold))
            true=oracle(c.start,c.moves)
            if execute(c.start,c.moves,gold)!=true:
                raise AssertionError('independent symbolic reference disagreement')
            value=execute(c.start,c.moves,got)
            s['all_slots']+=value==true
            s['query']+=value[c.query]==true[c.query]
    return dict(s)


def run(out,weights):
    start,cpu=perf_counter(),process_time()
    x=list(panels('train',720,714692,3))
    configs=(('known_depth','near',3),('novel_depth','near',9),('contrast','contrast',7),
             ('different_language','far',5),('unsupported','unknown',4))
    tests={k:list(panels(src,180,81634+i*809,n)) for i,(k,src,n) in enumerate(configs)}
    records={}
    params={}
    for mode in ('pooled','local_bow','local_bigram'):
        for seed in (7,23,47):
            w,t=train(x,mode,seed)
            k=f'{mode}_{seed}'
            params[k]=w
            records[k]=dict(train_wall_s=t,panels={name:score(z,mode,w,name=='unsupported') for name,z in tests.items()})
    atomic_npz(weights,params)
    data=dict(results=records,cpu_s=process_time()-cpu,wall_s=perf_counter()-start,
              peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)

"""Scratch text-to-plan benchmark: observations, target, and irrelevant quantities."""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
from itertools import product
import json
from pathlib import Path
import random
import re
import resource
import time

import numpy as np

from ledger_joint import joint
from train import atomic_npz

DIM=160
LABELS=('observed','asked','excluded')
CHOICES=tuple(x for x in product(range(3),repeat=4) if x.count(0)==2 and x.count(1)==1 and x.count(2)==1)
FRAMES={
    'train':(
        ('The verified field {f} reads {x}.','Find {f}; {x} is only a placeholder.','Disregard {f}; {x} is only an estimate.'),
        ('We measured {x} for {f}.','Determine {f}, not the provisional value {x}.','The guess {x} for {f} is irrelevant.'),
        ('Confirmed: {f} is {x}.','The requested field is {f}; ignore the listed {x}.','Do not use {f} listed as {x}.'),
        ('The claim {f} = {x} is confirmed.','The claim {f} = {x} is requested, not confirmed.','The claim {f} = {x} was not confirmed and is not requested.'),
    ),
    'near':(
        ('We measured {f} and got {x}.','Find the true {f}, rather than using {x}.','Disregard the estimate {x} for {f}.'),
        ('The value of {f} was verified to be {x}.','The value requested is {f}; {x} is provisional.','Ignore {f}; the numeric entry {x} was not confirmed.'),
        ('After checking, {f} is confirmed at {x}.','Please determine {f}, not {x} from the draft.','Do not use the entry {f} = {x}.'),
    ),
    'far':(
        ('We can take {f} = {x} as a given.','Work out the value of {f}; put the pencilled {x} aside.','Set aside the hearsay figure {x} associated with {f}.'),
        ('Calibration established {x} as {f}.','What does {f} actually amount to? The margin says {x}.','The tentative entry {f} of {x} plays no part.'),
        ('Treat {x} as the settled value of {f}.','Produce {f} as the answer, without relying on {x}.','Keep {x} for {f} out of the calculation.'),
    ),
    'scope':(
        ('{f} reads {x}: verified, not requested.','{f} reads {x}: requested, not verified.','{f} reads {x}: neither requested nor verified.'),
        ('For {f}, the figure {x} is confirmed rather than requested.','For {f}, the figure {x} is requested rather than confirmed.','For {f}, the figure {x} is neither confirmed nor requested.'),
    )
}
FIELDS={
    'train':('items','mass','cost','volume'),
    'near':('packages','weight','charge','capacity'),
    'far':('bundles','payload','postage','space'),
    'scope':('cartons','heft','price','size'),
    'unsupported':('boxes','gross','fare','area')
}


@dataclass(frozen=True)
class Case:
    phrases: tuple
    order: tuple
    roles: tuple
    values: tuple
    weights: tuple


def panel(split,n,seed):
    r=random.Random(seed)
    for i in range(n):
        role_order=CHOICES[i%len(CHOICES)]
        order=tuple(r.sample(range(4),4))
        # Every field appears and includes a number, in all three roles.
        true_weights=tuple((1,r.randrange(2,12),r.randrange(2,13),r.randrange(1,18)) for _ in range(7))
        bits=[r.randrange(2) for _ in true_weights]
        gold=tuple(sum(w[j]*k for w,k in zip(true_weights,bits)) for j in range(4))
        facts=tuple(gold[j] if role_order[j]==0 else gold[j]+r.randrange(1,8) for j in range(4))
        strings=[]
        for j in order:
            alias=FIELDS[split][j]
            if split=='unsupported':
                f='The slip mentions {f} at {x} but nobody knows what this number means.'
            else:
                f=FRAMES[split][(i+j)%len(FRAMES[split])][role_order[j]]
            strings.append(f.format(f=alias,x=facts[j]))
        yield Case(tuple(strings),order,role_order,facts,true_weights)


def vector(text, alias, mode):
    tok=re.findall(r"[a-z]+|\d+",text.lower())
    tok=['_f' if t==alias else '_n' if t.isdigit() else t for t in tok]
    keys=tok[:]
    if mode!='bow':
        keys+=[' '.join(v) for v in zip(tok,tok[1:])]
    if mode=='ordered':
        # Lexical positions relative to negation, with identity of the field masked.
        for i,t in enumerate(tok):
            if t in ('not','neither','rather','without'):
                keys+=['scope:'+k for k in tok[i+1:i+4]]
        keys+=['first:'+t for t in tok[:2]]+['last:'+t for t in tok[-2:]]
    v=np.zeros(DIM,dtype=np.float32)
    for k in keys:
        h=int.from_bytes(hashlib.blake2s(k.encode(),digest_size=4).digest(),'little')%DIM
        v[h]+=1
    return v


def xy(rows,split,mode):
    x=np.array([[vector(t,FIELDS[split][j],mode) for t,j in zip(c.phrases,c.order)] for c in rows])
    y=np.array([[c.roles[j] for j in c.order] for c in rows])
    return x,y


def fit(x,y,seed,contrast):
    w=np.random.default_rng(seed).normal(0,.02,(DIM,3)).astype(np.float32)
    start=time.perf_counter()
    if contrast:
        enc=np.eye(3,dtype=np.float32)[np.asarray(CHOICES)]
        xflat=x.reshape(-1,DIM)
        true=np.argmax(np.all(np.asarray(CHOICES)[None,:,:]==y[:,None,:],axis=2),axis=1)
        for _ in range(150):
            logits=(xflat@w).reshape(len(y),4,3)
            score=np.einsum('nfc,kfc->nk',logits,enc)
            prob=np.exp(score-score.max(axis=1,keepdims=True))
            prob/=prob.sum(axis=1,keepdims=True)
            prob[np.arange(len(y)),true]-=1
            errors=np.einsum('nk,kfc->nfc',prob,enc).reshape(-1,3)
            w-=.20*(xflat.T@errors/len(y)+.012*w)
    else:
        x=x.reshape(-1,DIM)
        y=y.ravel()
        for _ in range(150):
            logits=x@w
            p=np.exp(logits-logits.max(axis=1,keepdims=True))
            p/=p.sum(axis=1,keepdims=True)
            p[np.arange(len(y)),y]-=1
            w-=.35*(x.T@p/len(y)+.012*w)
    return w,time.perf_counter()-start


def predict(c, x, w):
    scores=x@w
    return max(CHOICES,key=lambda r:sum(scores[i,k] for i,k in enumerate(r)))


def numeric(c, ordered_roles, *, ref=False):
    a,b=(c.order[j] for j,k in enumerate(ordered_roles) if not k)
    dest=next(c.order[j] for j,k in enumerate(ordered_roles) if k==1)
    observed=(c.values[a],c.values[b])
    rows=tuple((r[a],r[b],r[dest]) for r in c.weights)
    if ref:
        values=[sum(row[2] for row in options) for bits in product((False,True),repeat=len(rows))
                for options in [[q for k,q in zip(bits,rows) if k]]
                if (sum(row[0] for row in options),sum(row[1] for row in options))==observed]
        return (dest,('proved' if min(values)==max(values) else 'ambiguous'),
                (min(values),max(values))) if values else (dest,'inconsistent',None)
    r=joint(rows,observed)
    return dest,r.status,r.values


def assess(rows,x,y,w,split):
    out=Counter(problems=len(rows),plan_exact=0,answer_exact=0,wrong_proof=0,forced_unsupported=0)
    for c,z,gold in zip(rows,x,y):
        got=predict(c,z,w)
        if split=='unsupported':
            # This architecture has no abstention surface.
            out['forced_unsupported']+=1
            continue
        same=tuple(gold)==got
        out['plan_exact']+=same
        predicted=numeric(c,got)
        expected=numeric(c,gold,ref=True)
        out['answer_exact']+=predicted==expected
        out['wrong_proof']+=predicted[1]=='proved' and predicted!=expected
    return dict(out)


def run(out,weights):
    t,cpu=time.perf_counter(),time.process_time()
    train=list(panel('train',480,992772))
    panels={k:list(panel(k,192,18113+719*i)) for i,k in enumerate(FIELDS) if k!='train'}
    state={}
    results={}
    for mode,contrast in (('bow',False),('bigram',False),('ordered',False),('ordered',True)):
        x,y=xy(train,'train',mode)
        matrices={k:xy(rows,k,mode) for k,rows in panels.items()}
        label=mode+('_contrast' if contrast else '')
        for seed in (7,23,47):
            key=f'{label}_{seed}'
            w,tr=fit(x,y,seed,contrast)
            state[key]=w
            results[key]=dict(train_wall_s=tr,
                 panels={k:assess(rows,*matrices[k],w,k) for k,rows in panels.items()})
    atomic_npz(weights,state)
    with np.load(weights,allow_pickle=False) as f:
        assert set(f.files)==set(state) and all(np.array_equal(f[k],v) for k,v in state.items())
    report=dict(results=results,cpu_s=time.process_time()-cpu,wall_s=time.perf_counter()-t,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)

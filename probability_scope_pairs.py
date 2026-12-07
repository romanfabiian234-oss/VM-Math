"""Matched comparison: direction-bearing cue polarity vs token shortcuts."""
import argparse
import json
from pathlib import Path
import re
import resource
from time import perf_counter,process_time

import numpy as np

from probability_scope import assess,episodes,feature
from train import atomic_npz

POS={'conditional','retain','use','include','condition'}
NEG={'unconditional','ignore','discard','drop','omit'}
TRAIN=(
 ('Retain, not discard, the record of {n}; find chance of {t}.',
  'Discard, not retain, the record of {n}; find chance of {t}.'),
 ('Use rather than omit the record of {n}; probability of reaching {t}.',
  'Omit rather than use the record of {n}; probability of reaching {t}.'),
 ('Find the probability of reaching {t}: conditional, not unconditional, on {n}.',
  'Find the probability of reaching {t}: unconditional, not conditional, on {n}.'),
)
BEYOND=(
 ('We need conditional rather than unconditional chance for {t} on the count {n}.',
  'We need unconditional rather than conditional chance for {t} on the count {n}.'),
 ('Include instead of dropping the actual count {n}; chance of reaching {t}.',
  'Drop instead of including the actual count {n}; chance of reaching {t}.'),
 ('Do not discard, but retain, the count of {n} for the question about {t}.',
  'Do not retain, but discard, the count of {n} for the question about {t}.'),
)
REJECT=(
 ('The term conditional is merely quoted for {n}; judge whether {t} should be conditioned at all.',
  'Ignoring versus retaining {n} is undecided; no probability process for {t} is supplied.'),
 ('Before asking about {t}, someone contradicted the report {n}; do not assume it is reliable.',
  'The record suggests {n}, or perhaps a different count. A request about {t} is pending.'),
)


def feat(text,scoped):
    v=feature(text,'bigram')
    z=np.zeros(4,np.float32)
    if scoped:
        tok=re.findall(r'[a-z]+|[,:;.]',text.lower())
        inv=False
        for i,w in enumerate(tok):
            if w in (';',':','.', 'but','yet'):
                inv=False
            if w=='not' or tuple(tok[i:i+2]) in (('rather','than'),('instead','of')):
                inv=True
            if w in POS or w in NEG:
                z[(0 if w in POS else 2)+(1 if inv else 0)]+=1
        # Local bounded negation cues; an unrecognized construction remains unsafe.
    return np.concatenate((v,z*2))


def recast(raw,frames):
    for i,(_,_,e,u,n,t,a,b) in enumerate(raw):
        yes,no=frames[i%len(frames)]
        yield yes.format(n=n,t=t),no.format(n=n,t=t),e,u,n,t,a,b


def fit(rows,scoped,seed):
    x=np.array([feat(z,scoped) for a,b,*_ in rows for z in (a,b)])
    y=np.tile(np.array([1.,0.],np.float32),len(rows))
    w=np.random.default_rng(seed).normal(0,.015,x.shape[1]).astype(np.float32)
    t=perf_counter()
    for _ in range(160):
        p=1/(1+np.exp(-np.clip(x@w,-25,25)))
        w-=.30*((x.T@(p-y))/len(y)+.008*w)
    return w,perf_counter()-t


def run(weights,out):
    t,cpu=perf_counter(),process_time()
    a=list(episodes('train',240,992761))
    b=list(episodes('train',120,139571))
    datasets={'ordinary':a+b,'paired':a+list(recast(b,TRAIN))}
    panels={
      'fresh_order':list(recast(episodes('near',120,561922),BEYOND)),
      'old_contrast':list(episodes('order',120,741429)),
      'far':list(episodes('far',120,578199)),
      'unsupported':list(recast(episodes('unsupported',120,661133),REJECT)),
    }
    outputs={}
    tensors={}
    for split,rows in datasets.items():
        for scope in (False,True):
            for seed in (7,23,47):
                label=f'{split}_{int(scope)}_{seed}'
                w,ts=fit(rows,scope,seed)
                tensors[label]=w
                outputs[label]=dict(train_wall_s=ts,
                   panels={n:assess(x,lambda s: feat(s,scope)@w>=0,n=='unsupported') for n,x in panels.items()})
    atomic_npz(weights,tensors)
    out.write_text(json.dumps(dict(results=outputs,cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                               peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
                               indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(a.weights,a.out)

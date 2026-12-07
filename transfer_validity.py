"""A matched negation/commitment gate, evaluated on disjoint complete frames."""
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
from transfer_roles import DIM, features, NAMES

PAIRS = {
    'train': (
        ('{S} sent {R} {N} credits.','{S} did not send {R} {N} credits.'),
        ('{R} received {N} credits from {S}.','{R} did not receive {N} credits from {S}.'),
        ('{S} gave {N} credits to {R}.','{S} planned to give {N} credits to {R}.'),
        ('{R} was given {N} credits by {S}.','{R} might be given {N} credits by {S}.'),
        ('{S} handed {R} {N} credits.','{S} promised to hand {R} {N} credits.'),
        ('{R} accepted {N} credits from {S}.','{R} refused {N} credits from {S}.'),
    ),
    'near': (
        ('{S} did send {R} {N} credits.','{S} did not actually send {R} {N} credits.'),
        ('{R} received exactly {N} credits from {S}.','{R} did not receive the {N} credits from {S}.'),
        ('{S} actually gave {N} credits to {R}.','{S} only planned to give {N} credits to {R}.'),
        ('{R} was finally given {N} credits by {S}.','{R} might have been given {N} credits by {S}.'),
    ),
    'far': (
        ('{S} remitted {N} credits to {R}.','{S} offered to remit {N} credits to {R}.'),
        ('{R} acquired {N} credits from {S}.','{R} expected to acquire {N} credits from {S}.'),
        ('Into {R} went {N} credits from {S}.','Into {R} would go {N} credits if {S} approved.'),
        ('{R} got {N} credits from {S}.','{R} heard {N} credits were owed by {S}.'),
    ),
    'contrast': (
        ('{S} sent, not merely promised, {N} credits to {R}.','{S} promised, not sent, {N} credits to {R}.'),
        ('{S} did not wait and sent {N} credits to {R}.','{S} did not send {N} credits and waited for {R}.'),
        ('{R} finally took {N} credits from {S}.','{R} nearly took {N} credits from {S}.'),
        ('{S} transferred {N} credits to {R} despite refusing earlier.',
         '{S} refused to transfer {N} credits to {R} after agreeing earlier.'),
    ),
}

# A baseline hypothesis fixed before evaluation: these lexical items
# suppress execution regardless of what their scope is.
MARKER = re.compile(r"\b(?:not|might|planned|plan|refused|promised|offered|expected|would|owed|nearly)\b")


def panel(kind, count, seed):
    rng = random.Random(seed)
    names = NAMES[{'contrast':'unmarked','far':'unseen_verb'}.get(kind,kind)]
    data = []
    for i in range(count):
        s,r = rng.sample(names,2)
        n = rng.randint(1,125)
        yes,no = PAIRS[kind][i%len(PAIRS[kind])]
        parts = tuple(x.format(S=s,R=r,N=n) for x in (yes,no))
        orders = tuple(tuple(sorted((s,r), key=p.index)) for p in parts)
        data.append((parts,orders))
    return data


def learn(rows, seed):
    x = np.array([features(t,n,False) for texts,names in rows for t,n in zip(texts,names)])
    y = np.tile(np.array([1.,0.],np.float32),len(rows))
    w = np.random.default_rng(seed).normal(0,.01,DIM).astype(np.float32)
    t = time.perf_counter()
    for _ in range(150):
        p=1/(1+np.exp(-np.clip(x@w,-25,25)))
        w-=.4*((x.T@(p-y))/len(y)+.006*w)
    return w,time.perf_counter()-t


def score(rows, pred):
    out = Counter(pairs=0,right_both=0,accepted_complete=0,unsafe_accept=0)
    for (yes,no),(yp,np_) in rows:
        a,b=bool(pred(yes,yp)),bool(pred(no,np_))
        out['pairs'] += 1
        out['right_both'] += a and not b
        out['accepted_complete'] += a
        out['unsafe_accept'] += b
    return dict(out)


def run(out, weights):
    started,cpu=time.perf_counter(),time.process_time()
    train=panel('train',480,643831)
    tests={n:panel(n,240,73911+i*7361) for i,n in enumerate(PAIRS) if n!='train'}
    tensors={}
    records={}
    for seed in (7,23,47):
        key=f'model_{seed}'
        tensors[key],elapsed=learn(train,seed)
        records[key]={'train_wall_s':elapsed}
    atomic_npz(weights,tensors)
    with np.load(weights,allow_pickle=False) as model:
        for k in model.files:
            w=model[k]
            for bound in (0.5,0.9,0.99):
                logit=np.log(bound/(1-bound))
                records[k][str(bound)]={n:score(x,lambda t,p: features(t,p,False)@w>=logit)
                                        for n,x in tests.items()}
    result=dict(models=records,
                markers={n:score(x,lambda t,p: not MARKER.search(t.lower())) for n,x in tests.items()},
                wall_s=time.perf_counter()-started,cpu_s=time.process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    args=p.parse_args()
    run(args.out,args.weights)

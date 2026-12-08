"""Deterministic matched operation-pair sampling for V23, TRAIN only."""
from collections import Counter
from itertools import product
from hashlib import sha256

import numpy as np


OPERATORS=('+','-','*')
PAIRS=tuple(product(OPERATORS,repeat=2))


def make_buckets(rows):
    groups={k:[] for k in PAIRS}
    for i,row in enumerate(rows):
        p=row['plan']
        if len(p)!=5 or (p[1],p[3]) not in groups:
            raise ValueError('unexpected approved operator pair')
        groups[p[1],p[3]].append(i)
    if any(not v for v in groups.values()):
        raise ValueError('every operator pair needs positive train support')
    return tuple(np.asarray(groups[k],dtype=np.int64) for k in PAIRS)


def draw(buckets,seed,step,batch=24):
    """Same class sequence for both cohorts, independent of bucket widths."""
    if type(step) is not int or step<1 or type(batch) is not int or batch<9 or len(buckets)!=9:
        raise ValueError('expect positive step and at least one example per class')
    quotient,remainder=divmod(batch,9)
    # Across all steps these rotating extras differ by at most one per class.
    extras={(remainder*(step-1)+i)%9 for i in range(remainder)}
    idx=[];labels=[]
    for k,g in enumerate(buckets):
        n=quotient+(k in extras)
        if not len(g):raise ValueError('empty operator bucket')
        rg=np.random.default_rng(np.random.SeedSequence([721903,seed,step,k]))
        idx.extend(g[rg.integers(0,len(g),size=n)].tolist());labels.extend([k]*n)
    order=np.random.default_rng(np.random.SeedSequence([127912,seed,step])).permutation(batch)
    return np.asarray(idx,dtype='<i8')[order],np.asarray(labels,dtype='<i8')[order]


def audit(rows,seed,steps=650,batch=24):
    b=make_buckets(rows)
    c=Counter();ids=set();class_hash=sha256();example_hash=sha256()
    for s in range(1,steps+1):
        idx,labels=draw(b,seed,s,batch)
        class_hash.update(labels.tobytes());example_hash.update(idx.tobytes())
        ids.update(idx.tolist());c.update(labels.tolist())
        if any((rows[int(i)]['plan'][1],rows[int(i)]['plan'][3])!=PAIRS[int(k)]
               for i,k in zip(idx,labels,strict=True)):raise ValueError('matched class assignment failed')
    if max(c.values())-min(c.values())>1:raise ValueError('schedule is not balanced to one draw')
    return dict(rows=len(rows),distinct_rows_seen=len(ids),steps=steps,batch=batch,
                class_counts={''.join(k):c[i] for i,k in enumerate(PAIRS)},
                class_schedule_sha256=class_hash.hexdigest(),draw_sha256=example_hash.hexdigest())

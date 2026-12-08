"""Fixed, train-only sampling by coarse annotated program length."""
import numpy as np

BUCKET_WEIGHTS=(.06,.39,.23,.15,.17)


def buckets(rows):
    groups=[[] for _ in BUCKET_WEIGHTS]
    for i,(_,_,trace) in enumerate(rows):
        if not trace:
            raise ValueError("empty training plan")
        groups[min(len(trace),len(groups))-1].append(i)
    if any(not g for g in groups):
        raise ValueError("missing one of five predeclared length categories")
    return tuple(np.asarray(g,dtype=np.int64) for g in groups)


def sample_short(rng,train_buckets,size):
    category=rng.choice(len(train_buckets),size=size,p=BUCKET_WEIGHTS)
    out=np.empty(size,dtype=np.int64)
    for j,items in enumerate(train_buckets):
        at=category==j
        out[at]=rng.choice(items,size=int(at.sum()),replace=True)
    return out

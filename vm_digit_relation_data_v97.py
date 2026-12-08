"""Original V97 offline decimal-prefix relation labels, no inference use."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random

RELATIONS=(0,1,2)
FIRST_DIGIT_PAIRS=tuple(combinations(range(10),2))


def _class(a,b):
    return 0 if a<b else 2 if a>b else 1


def _label(a,b):
    """Independent exact integer prefixes; retain leading zeros in model input."""
    left=right=0
    result=[]
    for x,y in zip(a,b,strict=True):
        left=left*10+x
        right=right*10+y
        result.append(_class(left,right))
    return result


def batch(seed,step,width,n):
    """Return (left_digits,right_digits,prefix_relation_classes), each n×width."""
    if any(type(v) is not int for v in (seed,step,width,n)) or step<0 or width not in (1,2,3) or not 1<=n<=16384:
        raise ValueError('require integer seed/step, width1–3 and bounded batch size')
    rng=Random(f'vm-v97-decimal-prefix/{seed}/{step}/{width}/{n}')
    left,right,labels=[],[],[]
    # In a 3w window each decisive class sees every first-difference
    # position exactly once; equality also has w observations. The global
    # offset preserves that property even when over consecutive short batches.
    order=list(range(step*n,(step+1)*n))
    rng.shuffle(order)
    for index in order:
        rel=RELATIONS[index%3]
        at=(index//3)%width
        a=[rng.randrange(10) for _ in range(width)]
        b=a.copy()
        if rel!=1:
            low,high=rng.choice(FIRST_DIGIT_PAIRS)
            a[at],b[at]=(low,high) if rel==0 else (high,low)
            for j in range(at+1,width):
                a[j],b[j]=rng.randrange(10),rng.randrange(10)
        y=_label(a,b)
        expected=[1]*width if rel==1 else [1]*at+[rel]*(width-at)
        if y!=expected:
            raise AssertionError('independent prefix verifier disagreed with construction')
        left.append(a);right.append(b);labels.append(y)
    return left,right,labels


def audit(seed,steps=24,size=96):
    totals={}
    for width in (1,2,3):
        counts=Counter()
        digit_counts=[Counter(),Counter()]
        seen=set()
        start_zero=Counter()
        digest=sha256()
        for step in range(steps):
            l,r,y=batch(seed,step,width,size)
            digest.update(json.dumps((l,r,y),separators=(',',':')).encode())
            for a,b,g in zip(l,r,y,strict=True):
                at=next((j for j,(x,z) in enumerate(zip(a,b,strict=True)) if x!=z),None)
                counts[f'{g[-1]}:{at}']+=1
                start_zero[str(g[-1])]+=a[0]==0 or b[0]==0
                digit_counts[0].update(a);digit_counts[1].update(b)
                seen.add((tuple(a),tuple(b)))
        totals[width]=dict(examples=steps*size,unique_pairs=len(seen),
                           strata=counts,left_digits=digit_counts[0],right_digits=digit_counts[1],
                           examples_with_at_least_one_leading_zero=start_zero,sha256=digest.hexdigest())
    return dict(seed=seed,steps_per_width=steps,batch_size=size,widths=totals,
                classes={'0':'LT','1':'EQ','2':'GT'})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    path=p.parse_args().out
    path.write_text(json.dumps([audit(seed) for seed in (37,83)],sort_keys=True,indent=2)+'\n')

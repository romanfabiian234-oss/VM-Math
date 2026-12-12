"""Standalone conditional stability certificate for a FIXED ranking.

Only first-maximum path decoding over signed exact intermediates and output,
exactly three physical inputs with distinct positive values <=999999.
No per-world probability reweighting. The caller is responsible for
supplying a single input-independent score vector or demonstrating that
their scorer has that property. A result is about a typed partial integer
map, NOT the truth of a natural-language interpretation.
"""
from functools import lru_cache
from pathlib import Path
from hashlib import sha256
from collections import Counter
import argparse,json,math
import d12xar_colegal_proof as D
E=D.E;Q=D.C.Q
PLANS=E.plans(3)
KEYS=tuple(E.key(p)for p in PLANS)

def _triple(x):
    if type(x)not in (list,tuple)or len(x)!=3 or any(type(v)is not int or not 1<=v<=999999 for v in x)or len(set(x))!=3:
        raise ValueError('three distinct positive built-in integers up to 999999 required')
    return tuple(x)
def _scores(z):
    if type(z)not in (list,tuple)or len(z)!=len(PLANS):
        raise ValueError('one fixed 144-score vector required')
    if any(type(v)not in (int,float)or type(v)is float and not math.isfinite(v)for v in z):
        raise ValueError('finite built-in int or float scores required')
    return tuple(z)
def chosen(x,z):
    """Select the first legal score maximum, not a softmax mixture."""
    x=_triple(x);z=_scores(z)
    return max((i for i,p in enumerate(PLANS)if Q.value(p,x)is not None),key=z.__getitem__)

@lru_cache(maxsize=1)
def coverage():
    if not __debug__:raise RuntimeError('enable assertions for proof verification')
    domains,found,bad,unknown=D.classify()
    if unknown:raise RuntimeError('incomplete domain certificate')
    ids=tuple(domains.index(E.domain_key(p))for p in PLANS)
    pairs={tuple(sorted((i,j)))for i in ids for j in ids}
    if pairs!=set(found)|set(bad)or set(found)&set(bad):raise RuntimeError('inconsistent coverage')
    # Immutable matrix. Each entry is either a concrete witness for the
    # two corresponding paths, or None backed by six dual certificates.
    return tuple(tuple(found.get(tuple(sorted((i,j))))for i in ids)for j in ids)

def certify(x,z,*,reference=None):
    """If reference is omitted, certify the winner at x on its own domain.

    If supplied, reference must be a legal three-physical-slot plan at x.
    Returns a witness on failure; equal witness outputs do not collapse
    programs with different signed partial maps or exactness domains.
    """
    x=_triple(x);z=_scores(z);current=chosen(x,z)
    if reference is None:k=current
    else:
        E.validate(reference)
        if tuple(reference)not in PLANS:raise ValueError('expected three-slot plan')
        k=PLANS.index(tuple(reference))
        if Q.value(PLANS[k],x)is None:raise ValueError('undefined reference at supplied values')
    shared=coverage()[k]
    best=max((i for i,w in enumerate(shared)if w is not None),key=z.__getitem__)
    result=dict(reference=PLANS[k],chosen=PLANS[current],same_here=KEYS[current]==KEYS[k],stable=KEYS[k]==KEYS[best])
    if result['stable']:
        assert result['same_here']
    else:
        witness=shared[best]
        if chosen(witness,z)!=best:raise RuntimeError('witness ranking mismatch')
        y=Q.value(PLANS[k],witness);other=Q.value(PLANS[best],witness)
        assert y is not None and other is not None
        result.update(witness=witness,challenger=PLANS[best],reference_value=y,other_value=other,
            same_rational_map=E.rational_key(PLANS[k])==E.rational_key(PLANS[best]))
    return result

def audit():
    base=(0,1,2,0,0);divide=(0,1,2,3,0)
    z=[0]*144;z[PLANS.index(base)]=1;z[PLANS.index(divide)]=2
    a=certify((2,1,3),z);b=certify((1,2,3),z)
    assert a['chosen']==divide and a['stable'] and b['chosen']==base and not b['stable']
    invalid=0
    for v in [(0,2,3),(-1,2,3),(1,1,2),(1,2,1000000),(1,2,True),(1,2),(1,2,3,4),(1,2,3.)]:
        try:certify(v,z)
        except ValueError:invalid+=1
        else:raise AssertionError('accepted out of scope')
    for bad in [z[:-1],z+[1],z[:-1]+[float('nan')],z[:-1]+[float('inf')],z[:-1]+[False],[z]]:
        try:certify((1,2,3),bad)
        except ValueError:invalid+=1
        else:raise AssertionError('accepted unsupported scores')
    d=coverage();checks=Counter()
    for i,p in enumerate(PLANS):
        for j,q in enumerate(PLANS):
            w=d[i][i]
            z=[0]*144;z[i]=1;z[j]=2
            cert=certify(w,z,reference=p)
            reason='equal'if KEYS[i]==KEYS[j]else'disjoint'if d[i][j]is None else'overlap'
            assert cert['stable']==(reason!='overlap')
            checks[reason]+=1
    return dict(route='standalone_forced_priority_audit',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        example_own=a,example_competitor=b,declines=invalid,checks=checks,
        limits='Stable is always conditional on the requested partial map being defined. This is a typed, fixed-score test and does not check any language model.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=1);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();result=audit()
    with a.out.open('x')as f:json.dump(result,f,indent=2,sort_keys=True)

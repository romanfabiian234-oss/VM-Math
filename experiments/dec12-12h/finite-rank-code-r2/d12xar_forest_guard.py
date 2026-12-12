"""Validated API for the three-observation forest experiments.

Scope is a trusted typed mathematical description. This does NOT authorize
a text-to-forest coercion. Bad data raises ValueError; a nonintegral target
returns None and is neither rounded nor interpreted as infeasibility.
Use built-in tuples/lists and built-in ints only (never bool). Signed
arithmetic is the default; counts and positive apply to both the supplied
data and the reconstructed quantities. The experiments' original kernel
remains unchanged and only accepts already valid arguments by convention.
"""
from pathlib import Path
from hashlib import sha256
from itertools import product
from collections import Counter
import json,argparse
import d12xar_forest as F

def _sequence(value,n):
    if type(value)is not list and type(value)is not tuple:
        raise ValueError('expected built-in list or tuple')
    if len(value)!=n:raise ValueError('invalid arity')
    return tuple(value)

def _signed_int(x):
    if type(x)is not int:raise ValueError('expected built-in integer')
    return x

def _tree(tree):
    out=[]
    for i,edge in enumerate(_sequence(tree,3)):
        j,s=map(_signed_int,_sequence(edge,2))
        if not 0<=j<3 or s not in (-1,1)or (i==j and s!=1):
            raise ValueError('invalid edge')
        out.append((j,s))
    frozen=tuple(out)
    if any(not F.ancestors(frozen,i)for i in range(3)):
        raise ValueError('cyclic dependency')
    return frozen

def coefficients(tree):
    return F.weights(_tree(tree))

def evaluate(tree,x,den,*,profile='signed'):
    f=_tree(tree)
    v=tuple(map(_signed_int,_sequence(x,3)))
    if _signed_int(den)not in (1,3):raise ValueError('invalid aggregation')
    if type(profile)is not str or profile not in ('signed','counts','positive'):
        raise ValueError('invalid profile')
    values=F.restore(f,v)
    if profile!='signed'and min(v+values)<int(profile=='positive'):
        raise ValueError('quantity outside profile')
    value,rem=divmod(sum(values),den)
    return None if rem else value

def audit():
    bank=set(F.trees());counts=Counter()
    for f in product(product(range(3),(-1,1)),repeat=3):
        try:c=coefficients(f)
        except ValueError:
            assert f not in bank
            counts['bad_tree']+=1
            continue
        assert f in bank and c==F.weights(f);counts['valid_tree']+=1
        for x in product(range(-2,3),repeat=3):
            states=F.restore(f,x)
            for den in (1,3):
                y=F.query(c,den,x)
                for profile in ('signed','counts','positive'):
                    ok=profile=='signed' or all(q>=int(profile=='positive')for q in x+states)
                    try:r=evaluate(list(map(list,f)),list(x),den,profile=profile)
                    except ValueError:
                        assert not ok
                        counts[profile+'_rejected']+=1
                    else:
                        assert ok and y==r and (r is None or type(r)is int)
                        counts[profile+'_accepted']+=1
                        counts[profile+'_noninteger']+=r is None
    f=((0,1),(0,-1),(2,1))
    probes=[((0,-1),(0,-1),(2,1)),((0,1),(-1,1),(0,1)),((0,1),(0,True),(2,1)),((0,1),(0,-1),(2.,1))]
    for h in probes:
        try:evaluate(h,(3,6,9),3)
        except ValueError:counts['explicit_bad']+=1
        else:raise AssertionError('malformed')
    assert evaluate(f,[3,6,9],3)==3
    assert evaluate(f,[3,6,8],3)is None
    assert evaluate(f,[3,6,9],1)==9
    assert evaluate(f,[3,6,10**100+2],3)==(10**100+2)//3
    return dict(route='forest_validated_integer_entrypoint',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        kernel=sha256(Path(F.__file__).read_bytes()).hexdigest(),counts=counts,
        limits='Opt-in typed API, no text coverage, no default changes. Invalid profile inputs raise ValueError. Inclusion checks count nonintegral results as structurally valid calls.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True)
    a=p.parse_args();d=audit()
    with a.out.open('x')as f:json.dump(d,f,sort_keys=True,indent=2)

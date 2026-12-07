"""Exact few-slot probabilities with shared Boolean causes and polarities."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q
from affine_slice import rational
from swap_probability import Distribution


@dataclass(frozen=True)
class Flag:
    name:str
    positive:bool=True


def infer(size,actions,query,priors,*,limit=8192,work_cap=1_000_000):
    if (type(size) is not int or not 1<=size<=128 or not 1<=len(query)<=3
        or len(set(query))!=len(query) or any(type(i) is not int or not 0<=i<size for i in query)
        or any(type(x) is not int or x<1 for x in (limit,work_cap)) or len(priors)>128):
        raise ValueError('valid query and bounded frontier required')
    p={k:rational(v) for k,v in priors.items()}
    if any(not isinstance(k,str) or not k or not 0<=v<=1 for k,v in p.items()):
        raise ValueError('valid prior for each Boolean flag required')
    seq=[]
    first={}
    for i,(a,b,z) in enumerate(actions):
        if any(type(x) is not int or not 0<=x<size for x in (a,b)) or a==b:
            raise ValueError('invalid swap endpoint')
        if isinstance(z,Flag):
            if z.name not in p or type(z.positive) is not bool:
                raise ValueError('unknown or malformed flag')
            first.setdefault(z.name,i)
        else:
            z=rational(z)
            if not 0<=z<=1:
                raise ValueError('invalid probability')
        seq.append((a,b,z))
    states={(tuple(query),frozenset()):Q(1)}
    peak,n=1,0
    for i in range(len(seq)-1,-1,-1):
        a,b,key=seq[i]
        dst=defaultdict(Q)
        for (q,known),mass in states.items():
            swapped=tuple(b if j==a else a if j==b else j for j in q)
            if isinstance(key,Flag):
                name=key.name
                on=(name,True) in known
                fixed=on or (name,False) in known
                removed=known-{(name,True),(name,False)} if first[name]==i else known
                if swapped==q:
                    # A fresh independent flag not affecting this path may be
                    # integrated when first needed, without duplicate states.
                    choices=((q,removed,Q(1)),)
                elif fixed:
                    choices=((swapped if on==key.positive else q,removed,Q(1)),)
                else:
                    choices=tuple((swapped if z==key.positive else q,
                                   known|{(name,z)} if first[name]!=i else known,
                                   p[name] if z else 1-p[name]) for z in (False,True))
            elif swapped==q:
                choices=((q,known,Q(1)),)
            else:
                choices=((q,known,1-key),(swapped,known,key))
            for slots,info,weight in choices:
                if not weight:
                    continue
                n+=1
                v=dst[slots,info]+mass*weight
                if v.denominator.bit_length()>8192 or n>work_cap:
                    return Distribution('unresolved',{},peak,n)
                dst[slots,info]=v
                peak=max(peak,len(dst))
                if len(dst)>limit:
                    return Distribution('unresolved',{},peak,n)
        states=dst
    accum=defaultdict(Q)
    for (q,info),v in states.items():
        if info:
            raise RuntimeError('a saturated causal scope did not close')
        accum[q]+=v
    return Distribution('exact',dict(accum),peak,n)

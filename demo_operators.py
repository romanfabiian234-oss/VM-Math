"""Conservative in-context induction over a stated arithmetic operator library."""
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import product
from math import prod

from affine_slice import rational

OPS=('add','subtract','reverse-subtract','multiply','divide','reverse-divide','set')


def apply(op,x,y):
    if op=='add':return x+y
    if op=='subtract':return x-y
    if op=='reverse-subtract':return y-x
    if op=='multiply':return x*y
    if op=='divide':return x/y if y else None
    if op=='reverse-divide':return y/x if x else None
    if op=='set':return y
    raise ValueError('unknown operation')


def extract(demos):
    """Return exactly the closed library members consistent with all demos."""
    rows=tuple(tuple(map(rational,x)) for x in demos)
    if len(rows)>32:
        raise ValueError('too many demonstrations')
    return tuple(op for op in OPS if all(apply(op,a,b)==z for a,b,z in rows))


@dataclass(frozen=True)
class Output:
    status:str
    values:frozenset[Q]
    tried:int


def infer(initial, program, target, demonstrations, *, cap=4096):
    """Alias mapping is stationary within a program; no extrapolation beyond library."""
    if any(type(x) is not int for x in (target,cap)) or cap<1:
        raise ValueError('integer target and positive cap required')
    raw=tuple(map(rational,initial))
    if not 0<=target<len(raw) or len(raw)>64:
        raise ValueError('invalid target')
    calls=tuple((dst,src,alias,rational(k)) for dst,src,alias,k in program)
    if len(calls)>120:
        raise ValueError('program too long')
    for dst,src,alias,_ in calls:
        if any(type(j) is not int or not 0<=j<len(raw) for j in (dst,src)):
            raise ValueError('invalid register')
        if not isinstance(alias,str) or not len(alias)<=30 or not alias:
            raise ValueError('alias required')
    possibilities={k:extract(v) for k,v in demonstrations.items()}
    if any(not row for row in possibilities.values()):
        return Output('contradictory',frozenset(),0)
    aliases=sorted({a for _,_,a,_ in calls})
    cand=[possibilities.get(alias,OPS) for alias in aliases]
    if prod(map(len,cand))>cap:
        return Output('unresolved',frozenset(),0)
    outputs=set()
    count=0
    for choices in product(*cand):
        m=dict(zip(aliases,choices))
        v=list(raw)
        for dst,src,alias,k in calls:
            z=apply(m[alias],v[src],k)
            if z is None or max(z.numerator.bit_length(),z.denominator.bit_length())>2048:
                return Output('unresolved',frozenset(),count)
            v[dst]=z
        outputs.add(v[target])
        count+=1
    return Output('proved' if len(outputs)==1 else 'ambiguous',frozenset(outputs),count)

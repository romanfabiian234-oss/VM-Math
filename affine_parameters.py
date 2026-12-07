"""Exact query reduction with shared bounded or arbitrary rational inputs."""
from dataclasses import dataclass
from fractions import Fraction as Q

from affine_slice import Write,rational,transform


@dataclass(frozen=True)
class Assignment:
    write: Write
    inputs: tuple[tuple[str,int | Q], ...]=()


@dataclass(frozen=True)
class Range:
    status: str
    minimum: Q | None
    maximum: Q | None
    dependencies: tuple[tuple[str,Q], ...]
    exact_updates: int


def reduce_query(initial,program,query,bounds,*,max_names=128,max_bits=2048):
    values=tuple(map(rational,initial))
    if type(query) is not int or not 0<=query<len(values):
        raise ValueError('invalid query')
    if (type(max_names) is not int or type(max_bits) is not int or
        min(max_names,max_bits)<1 or len(bounds)>max_names or len(values)>max_names):
        raise ValueError('invalid resource contract')
    env={}
    for name,(lo,hi) in bounds.items():
        if not isinstance(name,str) or not name or len(name)>48:
            raise ValueError('invalid named input')
        a=None if lo is None else rational(lo)
        b=None if hi is None else rational(hi)
        if a is not None and b is not None and a>b:
            raise ValueError('empty input interval')
        env[name]=(a,b)
    events=tuple(program)
    for e in events:
        a=e.write
        if type(a.dst) is not int or not 0<=a.dst<len(values) or len(a.terms)+len(e.inputs)>max_names:
            raise ValueError('invalid assignment destination or too many terms')
        rational(a.const)
        for i,k in a.terms:
            if type(i) is not int or not 0<=i<len(values):
                raise ValueError('invalid assignment source')
            rational(k)
        for name,k in e.inputs:
            if name not in env:
                raise ValueError('undeclared input')
            rational(k)
    form=(((query,Q(1)),),Q(0))
    pending={}
    count=0
    for e in reversed(events):
        active=dict(form[0]).get(e.write.dst,Q(0))
        if not active:
            continue
        count+=1
        form=transform(form,e.write)
        for name,k in e.inputs:
            pending[name]=pending.get(name,Q(0))+active*k
        if any(max(q.numerator.bit_length(),q.denominator.bit_length())>max_bits
               for q in (*(k for _,k in form[0]),form[1],*pending.values())):
            return Range('unresolved',None,None,(),count)
    deps=tuple(sorted((name,k) for name,k in pending.items() if k))
    low=high=form[1]+sum(values[i]*a for i,a in form[0])
    for name,k in deps:
        a,b=env[name]
        if k<0:
            a,b=b,a
        low=None if a is None or low is None else low+a*k
        high=None if b is None or high is None else high+b*k
    status='proved' if low is not None and low==high else 'range'
    return Range(status,low,high,deps,count)

"""Exact backwards query execution under bounded affine action choices."""
from dataclasses import dataclass
from fractions import Fraction as Q


@dataclass(frozen=True)
class Write:
    dst: int
    terms: tuple[tuple[int,int | Q], ...]
    const: int | Q = 0


@dataclass(frozen=True)
class Answer:
    status: str
    values: frozenset[Q]
    visits: int
    dead_events: int
    peak_forms: int


def rational(v):
    if type(v) is not int and not isinstance(v,Q):
        raise ValueError('exact integer or fraction required')
    return Q(v)


def transform(form, action):
    coeffs,bias=form
    old=dict(coeffs)
    weight=old.pop(action.dst,Q(0))
    if not weight:
        return form
    for src,k in action.terms:
        old[src]=old.get(src,Q(0))+weight*k
    return tuple(sorted((x,c) for x,c in old.items() if c)),bias+weight*action.const


def evaluate(values, actions, query, *, limit=1024, max_terms=64, max_visits=100_000):
    """A sequence of explicit disjunctions; each disjunction is independent."""
    v=tuple(map(rational,values))
    if not v or len(v)>max_terms or type(query) is not int or not 0<=query<len(v):
        raise ValueError('valid finite state and query required')
    if any(type(v) is not int or v<1 for v in (limit,max_terms,max_visits)):
        raise ValueError('positive integer resource limits required')
    seq=tuple(tuple(x) for x in actions)
    for alts in seq:
        if not alts:
            raise ValueError('an action must have at least one possible interpretation')
        for a in alts:
            if type(a.dst) is not int or not 0<=a.dst<len(v) or len(a.terms)>max_terms:
                raise ValueError('invalid bounded destination or terms')
            for i,k in a.terms:
                if type(i) is not int or not 0<=i<len(v):
                    raise ValueError('invalid source')
                rational(k)
            rational(a.const)
    forms={(((query,Q(1)),),Q(0))}
    visits,dead,peak=0,0,1
    for alts in reversed(seq):
        targets={x.dst for x in alts}
        if not any(i in targets for coeffs,_ in forms for i,c in coeffs):
            dead+=1
            continue
        new=set()
        for f in forms:
            for a in alts:
                visits+=1
                if visits>max_visits:
                    return Answer('unresolved',frozenset(),visits,dead,peak)
                g=transform(f,a)
                if any(max(k.numerator.bit_length(),k.denominator.bit_length())>2048
                       for k in (*(k for _,k in g[0]),g[1])):
                    return Answer('unresolved',frozenset(),visits,dead,peak)
                new.add(g)
                peak=max(peak,len(new))
                if len(new)>limit:
                    return Answer('unresolved',frozenset(),visits,dead,peak)
        forms=new
    out=frozenset(bias+sum(v[x]*k for x,k in coeffs) for coeffs,bias in forms)
    return Answer('proved' if len(out)==1 else 'ambiguous',out,visits,dead,peak)

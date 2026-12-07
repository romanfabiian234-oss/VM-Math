"""Robust operator evidence under an explicit bound on faulty sources."""
from collections import defaultdict
from dataclasses import dataclass

from affine_slice import rational
from demo_operators import OPS,apply


@dataclass(frozen=True)
class Evidence:
    status:str
    results:frozenset
    hypotheses:tuple[str,...]


def infer_sources(rows,query,*,faults=0):
    """A source may repeat or err many times but contributes one fault unit.

    This procedure does not infer the fault bound or source independence.
    Output remains conditional on an externally justified guarantee.
    """
    if type(faults) is not int or faults<0:
        raise ValueError('nonnegative source fault budget required')
    groups=defaultdict(list)
    for name,x,y,z in rows:
        if not isinstance(name,str) or not 1<=len(name)<=60:
            raise ValueError('explicit source required')
        groups[name].append(tuple(map(rational,(x,y,z))))
    if len(groups)>64 or sum(map(len,groups.values()))>1024:
        raise ValueError('too many observations')
    x,y=map(rational,query)
    active=tuple(op for op in OPS if sum(any(apply(op,p,q)!=z for p,q,z in block)
                                          for block in groups.values())<=faults)
    if not active:
        return Evidence('contradictory',frozenset(),())
    vals=frozenset(apply(k,x,y) for k in active)
    if None in vals:
        return Evidence('unresolved',frozenset(),active)
    return Evidence('proved' if len(vals)==1 else 'ambiguous',vals,active)

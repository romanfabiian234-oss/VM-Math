"""Report how source-fault assumptions change a conditional arithmetic answer."""
from collections import defaultdict
from dataclasses import dataclass

from affine_slice import rational
from demo_operators import apply,OPS


@dataclass(frozen=True)
class Margin:
    best_required_faults:int
    result:object
    first_challenging_faults:int | None
    source_count:int
    status:str


def evaluate(rows, query, *, dependence=None):
    """Group known correlated sources before analyzing robustness.

    None for first_challenging_faults means no arithmetic hypothesis in
    the library changes the answer. This is conditional on model-family
    completeness, not a probability or proof that reports are independent.
    """
    groups=defaultdict(list)
    dependence=dependence or {}
    for src,a,b,z in rows:
        if not isinstance(src,str) or not src:
            raise ValueError('source required')
        family=dependence.get(src,src)
        if not isinstance(family,str) or not family:
            raise ValueError('source provenance group required')
        groups[family].append(tuple(map(rational,(a,b,z))))
    if len(groups)>64 or sum(map(len,groups.values()))>1024:
        raise ValueError('too many observations')
    x,y=map(rational,query)
    scores=[(sum(any(apply(op,a,b)!=z for a,b,z in observations)
                 for observations in groups.values()), apply(op,x,y)) for op in OPS]
    least=min(k for k,_ in scores)
    accepted={v for faults,v in scores if faults==least}
    if len(accepted)!=1 or None in accepted:
        return Margin(least,None,least,len(groups),'ambiguous')
    answer=next(iter(accepted))
    barrier=min((k for k,value in scores if value!=answer),default=None)
    return Margin(least,answer,barrier,len(groups),'conditional' if barrier is not None else 'library-invariant')

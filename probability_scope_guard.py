"""Safe numeric agreement when both interpretations of a count are licensed."""
from dataclasses import dataclass
from fractions import Fraction as Q

from conditional_threshold import chance


@dataclass(frozen=True)
class Decision:
    status:str
    probability:Q | None
    interpretations:int


def resolve(events,count,threshold,*,mode,limit=6000):
    """Mode is an attested input; ambiguous means precisely these two readings.

    An arbitrary unparsed question, uncertain sampling model, or unknown
    event-dependence does not establish such a narrow contract.
    """
    if mode not in ('given-count','without-count','both-readings','unparsed'):
        raise ValueError('unknown observation role declaration')
    if mode=='unparsed':
        return Decision('unsupported',None,0)
    events=tuple(events)
    read_count=('given-count','without-count') if mode=='both-readings' else (mode,)
    out=[]
    for reading in read_count:
        e=events if reading=='given-count' else tuple((0,b,p) for _,b,p in events)
        total=count if reading=='given-count' else 0
        out.append(chance(e,total,threshold,limit=limit))
    if any(x.status=='unresolved' for x in out):
        return Decision('unresolved',None,len(out))
    if any(x.status=='impossible' for x in out):
        return Decision('impossible' if all(x.status=='impossible' for x in out) else 'ambiguous',
                        None,len(out))
    values={x.tail for x in out}
    return Decision('proved' if len(values)==1 else 'ambiguous',
                    next(iter(values)) if len(values)==1 else None,len(out))

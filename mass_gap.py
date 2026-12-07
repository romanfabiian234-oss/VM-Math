"""Finite possible answers for anchored nonnegative mass-gap chains."""
from dataclasses import dataclass
from fractions import Fraction as Q


@dataclass(frozen=True)
class Finite:
    status: str
    values: tuple = ()
    visits: int = 0


def bounded(d):
    if type(d) not in (int,Q) or min(d,0)<0:
        raise ValueError("nonnegative rational amount required")
    out=Q(d)
    if max(out.numerator.bit_length(),out.denominator.bit_length())>128:
        raise ValueError("amount too large")
    return out


def possible(anchor,gaps,checkpoints=(),*,position=None,max_states=4096):
    """Aggregate the exact possible values at a target index after all observations.

    The target index may lie before the final observations. A backward pass
    retains only complete paths; hitting a limit never claims unknown or precise.
    """
    if not 1<=max_states<=4096 or len(gaps)>60:
        raise ValueError("supported domain")
    value=bounded(anchor)
    gs=tuple(map(bounded,gaps))
    t=len(gs) if position is None else position
    if type(t) is not int or not 0<=t<=len(gs):
        raise ValueError("query index")
    by={}
    for i,a in checkpoints:
        if type(i) is not int or not 0<=i<=len(gs):
            raise ValueError("checkpoint index")
        a=bounded(a)
        if i in by and by[i]!=a:
            return Finite("inconsistent")
        by[i]=a
    if 0 in by and by[0]!=value:
        return Finite("inconsistent")
    layers=[{value}]
    visits=0
    for i,d in enumerate(gs,1):
        nxt=set()
        for v in layers[-1]:
            for x in (v-d,v+d):
                visits+=1
                if x>=0 and (i not in by or x==by[i]):
                    nxt.add(x)
            if len(nxt)>max_states:
                return Finite("resource_bound",visits=visits)
        if not nxt:
            return Finite("inconsistent",visits=visits)
        layers.append(nxt)
    good=layers[-1]
    for i in range(len(gs)-1,t-1,-1):
        d=gs[i]
        good={v for v in layers[i] if v+d in good or v-d in good}
        visits+=len(layers[i])
    vals=tuple(sorted(good))
    return Finite("proved" if len(vals)==1 else "ambiguous",vals,visits)


def intersect_anchored(start,end,gaps,*,at,max_states=4096):
    """Join two nonnegative state sets with anchors on both sides of the target."""
    if type(at) is not int or not 0<=at<=len(gaps) or len(gaps)>60:
        raise ValueError("invalid queried position")
    if not 1<=max_states<=4096:
        raise ValueError("state bound")
    start,end=bounded(start),bounded(end)
    gs=tuple(map(bounded,gaps))
    visits=0
    def advance(begin, ds):
        nonlocal visits
        current={begin}
        for d in ds:
            nxt=set()
            for x in current:
                for y in (x-d,x+d):
                    visits+=1
                    if y>=0:
                        nxt.add(y)
                if len(nxt)>max_states:
                    return None
            current=nxt
        return current
    up=advance(start,gs[:at])
    down=advance(end,reversed(gs[at:]))
    if up is None or down is None:
        return Finite("resource_bound",visits=visits)
    common=tuple(sorted(up & down))
    return Finite(("inconsistent" if not common else "proved" if len(common)==1
                   else "ambiguous"),common,visits)

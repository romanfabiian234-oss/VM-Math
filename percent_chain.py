"""Exact signed percentage changes of explicitly declared bases."""
from dataclasses import dataclass
from fractions import Fraction as Q


@dataclass(frozen=True)
class Result:
    status: str
    values: tuple = ()
    states: int = 0


def bounded(x):
    if type(x) not in (int,Q):
        raise ValueError("exact rational quantity required")
    q=Q(x)
    if max(q.numerator.bit_length(),q.denominator.bit_length())>128:
        raise ValueError("input coefficient bound")
    return q


def solve(stages,amount,*,known="initial",cap=2048):
    """All feasible outputs; the original is positive and balances nonnegative."""
    if known not in ("initial","final") or not 1<=len(stages)<=32 or type(cap) is not int or not 1<=cap<=4096:
        raise ValueError("bounded chain and known original or final amount required")
    a=bounded(amount)
    if a<0 or (known=="initial" and a==0):
        raise ValueError("positive original, nonnegative final")
    rows=tuple((bounded(rate)/100,b) for rate,b in stages)
    if any(not -1<=rate<=1 or b not in ("initial","current","either") for rate,b in rows):
        raise ValueError("signed percent within [-100,100]; declare its base")
    fs={Q(1)}
    work=0
    for r,b in rows:
        nxt=set()
        for f in fs:
            for k in ("initial","current") if b=="either" else (b,):
                v=f+r*(1 if k=="initial" else f)
                work+=1
                if v>=0:
                    nxt.add(v)
                if len(nxt)>cap:
                    return Result("resource_bound",states=work)
        fs=nxt
        if not fs:
            return Result("inconsistent",states=work)
    if known=="initial":
        vals={a*f for f in fs}
    elif not a and 0 in fs:
        return Result("unidentified_positive",states=work)
    elif not a:
        vals=set()
    else:
        vals={a/f for f in fs if f}
    return Result("inconsistent" if not vals else "proved" if len(vals)==1 else "ambiguous",
                  tuple(sorted(vals)),work)

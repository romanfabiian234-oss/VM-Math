"""Greedy proof when one observed coordinate identifies the entire subset."""
from dataclasses import dataclass

from ledger_bounds import LedgerResult


@dataclass(frozen=True)
class Greedy:
    path: str
    result: LedgerResult | None


def greedy_certificate(weights, observations, *, base=0):
    x,y=observations
    if any(type(x) is not int for x in (x,y,base)):
        raise ValueError("integer observation and base required")
    rows=tuple(weights)
    if any(type(a) is not int or type(b) is not int or type(c) is not int for a,b,c in rows):
        raise ValueError("integer contributions required")
    for axis in (0,1):
        signed=sorted((abs(row[axis]),j) for j,row in enumerate(rows))
        span=0
        for a,_ in signed:
            if a<=span:
                break
            span+=a
        else:
            require=observations[axis]-sum(min(0,row[axis]) for row in rows)
            if not 0<=require<=span:
                return Greedy(f'axis-{axis}',LedgerResult('inconsistent',None,0,len(rows)))
            act=[row[axis]<0 for row in rows]
            for a,j in reversed(signed):
                if require>=a:
                    act[j]=not act[j]
                    require-=a
            other=sum(row[1-axis] for row,ok in zip(rows,act) if ok)
            if require or other!=observations[1-axis]:
                return Greedy(f'axis-{axis}',LedgerResult('inconsistent',None,0,len(rows)))
            value=base+sum(row[2] for row,ok in zip(rows,act) if ok)
            return Greedy(f'axis-{axis}',LedgerResult('proved',(value,value),0,len(rows)))
    return Greedy('fallback',None)

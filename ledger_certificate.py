"""Cheap arithmetic certificates before the exact bounded ledger search."""
from dataclasses import dataclass
from functools import reduce
from math import gcd

from ledger_bounds import LedgerResult, infer


@dataclass(frozen=True)
class CertResult:
    result: LedgerResult
    path: str


def certified(weights, observed, *, base=0, budget=4096):
    if any(type(v) is not int for v in (observed,base,budget)) or budget < 1:
        raise ValueError("integer observation, base and positive budget required")
    pairs=tuple(weights)
    if any(type(a) is not int or type(b) is not int for a,b in pairs):
        raise ValueError("integer contributions required")
    g=reduce(gcd,(a for a,_ in pairs),0)
    if (not g and observed!=0) or (g and observed % g):
        return CertResult(LedgerResult('inconsistent',None,0,0),'gcd')
    if not g:
        low=base+sum(min(b,0) for _,b in pairs)
        high=base+sum(max(b,0) for _,b in pairs)
        return CertResult(LedgerResult('proved' if low==high else 'ambiguous',(low,high),0,0),'free')
    offset=sum(min(a,0) for a,_ in pairs)
    target=(observed-offset)//g
    mags=sorted(abs(a)//g for a,_ in pairs if a)
    if target<0 or target>sum(mags):
        return CertResult(LedgerResult('inconsistent',None,0,0),'interval')
    a0,b0=next((a,b) for a,b in pairs if a)
    if any(a0*b!=b0*a for a,b in pairs):
        return CertResult(infer(pairs,observed,base=base,budget=budget),'search')
    span=0
    for a in mags:
        # A gap invalidates the expansion proof, not the target. Earlier
        # coverage still suffices if it has already reached the target.
        if target<=span or a>span+1:
            break
        span+=a
    if target<=span:
        quotient, rem=divmod(b0*observed,a0)
        if rem:
            raise ArithmeticError("feasible proportional answer is not an integer")
        value=base+quotient
        return CertResult(LedgerResult('proved',(value,value),0,0),'complete-prefix')
    return CertResult(infer(pairs,observed,base=base,budget=budget),'search')

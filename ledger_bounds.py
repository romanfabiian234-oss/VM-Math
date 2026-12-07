"""Exact one-observation inference for a bounded linear ledger."""
from dataclasses import dataclass


@dataclass(frozen=True)
class LedgerResult:
    status: str
    values: tuple[int,int] | None
    peak_states: int
    work: int


def infer(weights, observed, *, base=0, budget=4096):
    """Each pair (a,b) contributes (a,b)*bit to observation and answer.

    Return exact answer min/max among assignments satisfying the observation.
    Entries need not be nonnegative. Tight pruning uses the unprocessed
    observation bounds. Never combine constraints by guessing a world.
    """
    if any(type(v) is not int for v in (observed,base,budget)) or budget < 1:
        raise ValueError("integer observation, base and positive budget required")
    pairs = tuple(weights)
    if any(type(a) is not int or type(b) is not int for a,b in pairs):
        raise ValueError("integer contributions required")
    low, high = sum(min(a,0) for a,_ in pairs), sum(max(a,0) for a,_ in pairs)
    if observed < low or observed > high:
        return LedgerResult('inconsistent',None,0,0)
    frontier={0:(base,base)}
    peak, work = 1,0
    for a,b in pairs:
        low -= min(a,0)
        high -= max(a,0)
        advanced = {}
        for known,(lo, hi) in frontier.items():
            for s, add in ((known,0),(known+a,b)):
                work += 1
                if not s+low <= observed <= s+high:
                    continue
                left, right = lo+add, hi+add
                if s in advanced:
                    u,v = advanced[s]
                    left,right = min(left,u), max(right,v)
                advanced[s] = (left,right)
                peak = max(peak,len(advanced))
                if len(advanced)>budget:
                    return LedgerResult('unresolved', None, peak, work)
        if not advanced:
            return LedgerResult('inconsistent',None,peak,work)
        frontier = advanced
    if observed not in frontier:
        return LedgerResult('inconsistent',None,peak,work)
    values=frontier[observed]
    return LedgerResult('proved' if values[0]==values[1] else 'ambiguous',values,peak,work)

"""Certificates first, followed by two bounded, exact search backends."""
from dataclasses import dataclass

from ledger_bounds import LedgerResult
from ledger_lattice import possible_lattice
from ledger_joint import joint
from ledger_split import split_exact
from ledger_superincreasing import greedy_certificate


@dataclass(frozen=True)
class Route:
    result: LedgerResult
    stages: tuple[str,...]


def solve(weights, obs, *, base=0, state_limit=4096, world_limit=8192, first='adaptive', certificates=True):
    w=tuple(weights)
    if first not in ('adaptive','grouped','split') or type(certificates) is not bool:
        raise ValueError("unknown solver route")
    if any(type(v) is not int or v<1 for v in (state_limit,world_limit)):
        raise ValueError("positive integer budgets required")
    if certificates:
        p=greedy_certificate(w,obs,base=base)
        if p.result is not None:
            return Route(p.result,(p.path,))
        if not possible_lattice(((a,b) for a,b,_ in w),obs):
            return Route(LedgerResult('inconsistent',None,0,0),('lattice',))
    n=len(w)
    rounds=[]
    # Few groups make exact grouped computation cheaper; high distinct
    # counts suggest split if its worst-case world count fits our hard cap.
    if first=='adaptive':
        eligible=(n<=24 and (1<<(n//2))+(1<<((n+1)//2)) <= world_limit)
        distinct=len({(a,b) for a,b,_ in w})
        first='split' if eligible and n>=12 and distinct*4>=3*n else 'grouped'
    routes=(first,'split' if first=='grouped' else 'grouped')
    for solver in routes:
        rounds.append(solver)
        if solver=='split':
            found=split_exact(w,obs,base=base,state_limit=state_limit,world_limit=world_limit)
        else:
            found=joint(w,obs,base=base,budget=state_limit)
        if found.status!='unresolved':
            return Route(found,tuple(rounds))
    return Route(found,tuple(rounds))

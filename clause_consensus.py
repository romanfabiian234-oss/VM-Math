"""Certified answer consensus over complete, explicitly typed candidate plans."""
from dataclasses import dataclass
from itertools import product
from ledger_joint import joint


@dataclass(frozen=True)
class Result:
    status: str
    target: int | None
    value: int | None
    plans: int
    feasible_plans: int


def compatible(allowed):
    return (role for role in product(*allowed)
            if role.count('observed')==2 and role.count('ask')==1 and role.count('excluded')==len(role)-3)


def consensus(weights, observations, allowed, *, truthful=False, budget=4096):
    """Four declared field roles, integer coefficients and truthful flag.

    `truthful` may be used only if the caller guarantees the actual selected
    observations describe at least one feasible world. We do not infer it
    from confidence; an unparsed text is not itself a closed role description.
    """
    if len(allowed)!=4 or len(observations)!=4 or type(truthful) is not bool:
        raise ValueError("four typed fields and boolean truth contract required")
    roles={'observed','ask','excluded'}
    if any(not opts or not set(opts)<=roles for opts in allowed):
        raise ValueError("empty or invalid role candidates")
    rows=tuple(weights)
    if any(len(row)!=4 or any(type(x) is not int for x in row) for row in rows) or any(
        type(x) is not int for x in observations):
        raise ValueError("four integer values required per event and observation")
    plans=tuple(compatible(tuple(tuple(sorted(set(x))) for x in allowed)))
    if not plans:
        return Result('contradictory-roles',None,None,0,0)
    feasible=[]
    blocked=False
    for plan in plans:
        a,b=[i for i,k in enumerate(plan) if k=='observed']
        target=plan.index('ask')
        p=joint(tuple((row[a],row[b],row[target]) for row in rows),
                (observations[a],observations[b]),budget=budget)
        if p.status=='inconsistent':
            if not truthful:
                blocked=True
        elif p.status=='unresolved':
            blocked=True
        else:
            feasible.append((target,p.status,p.values))
    if blocked:
        return Result('unresolved',None,None,len(plans),len(feasible))
    if not feasible:
        return Result('inconsistent',None,None,len(plans),0)
    first=feasible[0]
    if first[1]!='proved' or any(x!=first for x in feasible[1:]):
        return Result('unresolved',None,None,len(plans),len(feasible))
    return Result('proved',first[0],first[2][0],len(plans),len(feasible))

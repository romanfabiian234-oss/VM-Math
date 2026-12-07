"""Certified alternatives under a declared observation-outlier budget."""
from dataclasses import dataclass
from itertools import combinations
from noise_feasible import Feasible,project_goal,check_projected
from linear_goal import numeric,parse,solve,verify


@dataclass(frozen=True)
class Robust:
    status:str
    ranges:tuple=()
    scenarios:int=0
    calls:int=0
    viable:tuple=()
    minimum_ignored:int|None=None
    projections:int=0


def merge_intervals(items):
    """Union, not convex hull: preserve gaps between distinct explanations."""
    order=sorted(items,key=lambda r:(r[0] is not None,r[0]))
    stack=[]
    for lo,hi in order:
        if not stack:
            stack.append((lo,hi))
            continue
        old_l,old_h=stack[-1]
        if old_h is None or lo is None or lo<=old_h:
            stack[-1]=(old_l,None if old_h is None or hi is None else max(old_h,hi))
        else:
            stack.append((lo,hi))
    return tuple(stack)


def parallel_conflicts(n,known,obs):
    """Each emitted pair is a direct incompatible interval on the same linear form."""
    rows,_=parse(n,tuple(known)+tuple((m.row,m.reading) for m in obs),{})
    groups={}
    pairs=set()
    for j,(r,y) in enumerate(rows):
        e=numeric(obs[j-len(known)].radius) if j>=len(known) else numeric(0)
        if e<0:
            raise ValueError("negative radius")
        ids=() if j<len(known) else (j-len(known),)
        if not r:
            if abs(y)>e:
                pairs.add(ids)
            continue
        c=r[min(r)]
        key=tuple((x,a/c) for x,a in sorted(r.items()))
        b=y/c
        e=e/abs(c)
        for lo,hi,old in groups.get(key, ()):
            if b+e<lo or hi<b-e:
                pairs.add(old+ids)
        groups.setdefault(key,[]).append((b-e,b+e,ids))
    return tuple(sorted(pairs,key=lambda p:(len(p),p)))


def robust(n,known,obs,goal,budget,*,guided=True,max_scenarios=600,cap_each=6000,
           pairs_first=False):
    if (type(budget) is not int or not 0<=budget<=min(len(obs),3)
        or len(obs)>20 or not 1<=max_scenarios<=1200):
        raise ValueError("bounded repair problem")
    bank=tuple(obs)
    seen={}
    viable={}
    calls=projections=0
    resources=False
    fast=parallel_conflicts(n,known,bank) if guided and pairs_first else ()
    def query(removed):
        nonlocal calls,resources,projections
        if removed in seen:
            return seen[removed]
        if calls>=max_scenarios:
            resources=True
            return None
        remaining=tuple(i for i in range(len(bank)) if not removed>>i&1)
        calls+=1
        for fast_core in fast:
            if all(not removed>>i&1 for i in fast_core):
                seen[removed]=(Feasible("infeasible"),fast_core)
                return seen[removed]
        readings=tuple(bank[i] for i in remaining)
        p=project_goal(n,known,readings,goal,cap=cap_each)
        projections+=1
        if p.status=="resource_bound":
            resources=True
            seen[removed]=(p,None)
        elif not check_projected(n,known,readings,goal,p):
            raise ArithmeticError("repair branch certificate invalid")
        elif p.status=="infeasible":
            # project_goal adds one exact equation defining the objective.
            start=2*(len(known)+1)
            core={remaining[(j-start)//2] for j,w in p.contradiction if w and j>=start}
            seen[removed]=(p,core)
        else:
            if p.lower is None or p.upper is None:
                zero=tuple((r,0) for r,b in known)+tuple((z.row,0) for z in readings)
                d=solve(n,zero,goal)
                if (p.lower is not None or p.upper is not None or d.status!="underdetermined"
                    or not verify(n,zero,goal,d)):
                    raise ArithmeticError("missing unboundedness certificate")
            seen[removed]=(p,None)
        return seen[removed]
    visited=set()
    def search(mask):
        if mask in visited:
            return
        visited.add(mask)
        z=query(mask)
        if z is None:
            return
        p,core=z
        count=mask.bit_count()
        if p.status=="resource_bound":
            return
        if count==budget:
            if p.status=="projected":
                viable[mask]=(p.lower,p.upper)
            return
        if p.status=="infeasible":
            choices=core
        else:
            # More admissible removals can expand the possible goal intervals.
            choices=[i for i in range(len(bank)) if not mask>>i&1]
        for i in choices:
            search(mask|(1<<i))
    if guided:
        search(0)
    else:
        for cut in combinations(range(len(bank)),budget):
            mask=sum(1<<i for i in cut)
            p=query(mask)
            if p and p[0].status=="projected":
                q=p[0]
                viable[mask]=(q.lower,q.upper)
            if resources:
                break
    ids=tuple(sorted(viable))
    out=merge_intervals(viable.values())
    # True minimum number removed is separate from the union computed using
    # exactly the allowed maximum. If needed, check lower cardinalities first.
    minimum=None
    if ids and not resources and guided:
        low={i.bit_count() for i,(p,_) in seen.items() if p.status=="projected"}
        minimum=min(low) if low else None
    return Robust("resource_bound" if resources else ("possible" if ids else "inconsistent"),
                  () if resources else out,len(ids),calls,ids,minimum,projections)

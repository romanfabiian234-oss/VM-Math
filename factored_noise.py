"""Proof-preserving connected-component projection for independent constraints."""
from dataclasses import dataclass
from fractions import Fraction as Q
from linear_goal import dot,numeric,parse,solve,verify
from measured_range import Observation
from noise_feasible import project_goal,check_projected


@dataclass(frozen=True)
class Joined:
    status:str
    low:Q|None=None
    high:Q|None=None
    low_point:tuple=()
    high_point:tuple=()
    checked_components:int=0
    visits:int=0


def factored(n,known,obs,goal,*,cap=30000):
    if not 1<=cap<=60000 or len(known)+len(obs)>384:
        raise ValueError("global budget")
    all_rows,q=parse(n,tuple(known)+tuple((z.row,z.reading) for z in obs),goal)
    if any(numeric(z.radius)<0 for z in obs):
        raise ValueError("radius")
    label=list(range(n))
    for lhs,rhs in all_rows:
        if lhs:
            group={label[i] for i in lhs}
            dst=min(group)
            label=[dst if k in group else k for k in label]
    blocks={g:tuple(i for i in range(n) if label[i]==g) for g in sorted(set(label))}
    maps={g:dict(zip(ids,range(len(ids)))) for g,ids in blocks.items()}
    hard={g:[] for g in blocks}
    measured={g:[] for g in blocks}
    for k,(a,b) in enumerate(all_rows):
        if not a:
            radius=Q(0) if k<len(known) else obs[k-len(known)].radius
            if abs(b)>radius:
                # This constant inequality is its own one-row contradiction.
                return Joined("inconsistent",checked_components=1)
            continue
        g=label[min(a)]
        row={maps[g][i]:v for i,v in a.items()}
        if k<len(known):
            hard[g].append((row,b))
        else:
            measured[g].append(Observation(row,b,obs[k-len(known)].radius))
    lo,hi=Q(0),Q(0)
    lpt,hpt={},{}
    work=checked=0
    unresolved=False
    for g,ids in blocks.items():
        left=cap-work
        if left<=0:
            return Joined("resource_bound",checked_components=checked,visits=work)
        tg={maps[g][i]:v for i,v in q.items() if i in maps[g]}
        p=project_goal(len(ids),hard[g],measured[g],tg,cap=left)
        work+=p.visits
        if p.status=="resource_bound":
            unresolved=True
            continue
        if not check_projected(len(ids),hard[g],measured[g],tg,p):
            raise ArithmeticError("component certificate did not replay")
        checked+=1
        if p.status=="infeasible":
            return Joined("inconsistent",checked_components=checked,visits=work)
        if p.lower is None or p.upper is None:
            # Prove a genuine nullspace direction, not just a missing endpoint.
            zero=tuple((r,0) for r,b in hard[g])+tuple((z.row,0) for z in measured[g])
            null=solve(len(ids),zero,tg)
            if (p.lower is not None or p.upper is not None or null.status!="underdetermined"
                or not verify(len(ids),zero,tg,null)):
                unresolved=True
            else:
                lo=hi=None
        else:
            if lo is not None:
                lo+=p.lower
                hi+=p.upper
            lpt.update((i,x) for i,x in zip(ids,p.endpoints[0][:-1]))
            hpt.update((i,x) for i,x in zip(ids,p.endpoints[1][:-1]))
    if unresolved:
        return Joined("resource_bound",checked_components=checked,visits=work)
    if lo is None:
        return Joined("unbounded",checked_components=checked,visits=work)
    for f,y in ((lpt,lo),(hpt,hi)):
        if dot(q,f)!=y:
            raise ArithmeticError("joined endpoint wrong")
        for k,(a,b) in enumerate(all_rows):
            radius=Q(0) if k<len(known) else obs[k-len(known)].radius
            if abs(dot(a,f)-b)>radius:
                raise ArithmeticError("joined witness violates a premise")
    return Joined("range",lo,hi,tuple(lpt[i] for i in range(n)),tuple(hpt[i] for i in range(n)),
                  checked,work)

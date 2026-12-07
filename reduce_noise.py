"""Exact elimination of calibration equalities before interval projection."""
from dataclasses import dataclass
from fractions import Fraction as Q
from linear_goal import Prepared,dot,parse,reduce_row,verify
from measured_range import Observation
from noise_feasible import project_goal,check_projected


@dataclass(frozen=True)
class Reduced:
    status:str
    low:Q|None=None
    high:Q|None=None
    endpoints:tuple=()
    variables:int=0
    visits:int=0


def via_equalities(n,known,obs,goal,*,cap=30000):
    rows,q=parse(n,tuple(known)+tuple((z.row,z.reading) for z in obs),goal)
    model=Prepared(n,known)
    if model.conflict is not None:
        if not verify(n,known,{},model.conflict):
            raise ArithmeticError("known contradiction did not verify")
        return Reduced("infeasible")
    undeclared=tuple(i for i in range(n) if i not in model.pivots)
    free={i:k for k,i in enumerate(undeclared)}
    def reduce(row,rhs):
        normal=dict(row)
        value,_=reduce_row(normal,rhs,{},model.pivots)
        return {free[i]:a for i,a in normal.items()},value
    z,sign=reduce(q,Q(0))
    readings=[(*reduce(a,b),m.radius) for (a,b),m in zip(rows[len(known):],obs)]
    if any(rad<0 for a,b,rad in readings):
        raise ValueError("negative error bound")
    def lift(point):
        f={i:x for i,x in zip(undeclared,point)}
        for i in sorted(model.pivots,reverse=True):
            a,b,_=model.pivots[i]
            f[i]=b-dot(a,f)
        for k,(row,reading) in enumerate(rows):
            rad=Q(0) if k<len(known) else obs[k-len(known)].radius
            if abs(dot(row,f)-reading)>rad:
                raise ArithmeticError("lifted witness violates a source row")
        return tuple(f[i] for i in range(n))
    if not free:
        if any(abs(b)>rad for _,b,rad in readings):
            return Reduced("infeasible")
        sample=lift(())
        return Reduced("projected",-sign,-sign,(sample,sample))
    bank=[Observation(a,b,rad) for a,b,rad in readings]
    p=project_goal(len(free),(),bank,z,cap=cap)
    if p.status=="resource_bound":
        return Reduced(p.status,variables=len(free),visits=p.visits)
    if not check_projected(len(free),(),bank,z,p):
        raise ArithmeticError("reduced certificate did not verify")
    if p.status=="infeasible":
        return Reduced("infeasible",variables=len(free),visits=p.visits)
    low=None if p.lower is None else p.lower-sign
    high=None if p.upper is None else p.upper-sign
    out=tuple(lift(f[:-1]) if f is not None else None for f in p.endpoints)
    for f,y in zip(out,(low,high)):
        if f is not None and dot(q,dict(enumerate(f)))!=y:
            raise ArithmeticError("incorrect lifted objective")
    return Reduced(p.status,low,high,out,variables=len(free),visits=p.visits)

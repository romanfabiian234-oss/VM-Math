"""Hard interval bounds for a rational goal from noisy linear observations."""
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations
from linear_goal import numeric,parse,solve,verify
from linear_measure import insert,residual,span


@dataclass(frozen=True)
class Observation:
    row:dict
    reading:Q
    radius:Q


@dataclass(frozen=True)
class Bounds:
    status:str
    low:Q|None=None
    high:Q|None=None
    lower_weights:tuple=()
    upper_weights:tuple=()
    visits:int=0


def lin_bounds(n,known,target,measurements,*,max_visits=20000):
    if len(measurements)>14 or not 1<=max_visits<=20000:
        raise ValueError("bounded bank")
    p=solve(n,known,{})
    if p.status=="inconsistent":
        if not verify(n,known,{},p):
            raise ArithmeticError("exact contradiction did not verify")
        return Bounds("known_inconsistent")
    if any(numeric(m.radius)<0 for m in measurements):
        raise ValueError("nonnegative radius required")
    given=tuple(known)
    all_rows,q=parse(n,given+tuple((m.row,numeric(m.reading)) for m in measurements),target)
    base=span(r for r,_ in all_rows[:len(given)])
    goal=residual(q,base)
    obs=tuple(residual(r,base) for r,_ in all_rows[len(given):])
    if residual(goal,span(obs)):
        return Bounds("unbounded_goal")
    lo=hi=None
    visits=0
    units=tuple(range(len(obs)))
    low_cert=high_cert=()
    for k in range(min(n-len(base),len(obs))+1):
        for ii in combinations(units,k):
            visits+=1
            if visits>max_visits:
                return Bounds("budget_outer",lo,hi,low_cert,high_cert,visits-1)
            piv={}
            for i in ii:
                piv=insert(piv,obs[i])
            if len(piv)!=len(ii) or residual(goal,piv):
                continue
            ra=given+tuple((measurements[i].row,0) for i in ii)
            homogeneous=tuple((r,0) for r,b in ra)
            p=solve(n,homogeneous,target)
            if p.status!="proved" or not verify(n,homogeneous,target,p):
                raise ArithmeticError("unexpected representation")
            full=[]
            mid=width=Q(0)
            for ix,w in p.weights:
                if ix<len(given):
                    full.append((ix,w))
                    mid+=w*given[ix][1]
                else:
                    k=ii[ix-len(given)]
                    full.append((k+len(given),w))
                    mid+=w*measurements[k].reading
                    width+=abs(w)*measurements[k].radius
            if lo is None or mid-width>lo:
                lo,low_cert=mid-width,tuple(full)
            if hi is None or mid+width<hi:
                hi,high_cert=mid+width,tuple(full)
            if lo is not None and hi is not None and lo>hi:
                return Bounds("bounds_conflict",lo,hi,low_cert,high_cert,visits)
    return Bounds("outer",lo,hi,low_cert,high_cert,visits)


def verify_sides(n,known,target,measurements,bounds):
    from linear_goal import update
    rows,q=parse(n,tuple(known)+tuple((x.row,x.reading) for x in measurements),target)
    if any(numeric(m.radius)<0 for m in measurements):
        return False
    for ws,end,sign in ((bounds.lower_weights,bounds.low,-1),
                        (bounds.upper_weights,bounds.high,1)):
        if end is None:
            return False
        out={}
        value=Q(0)
        for i,w in ws:
            if type(i) is not int or not 0<=i<len(rows) or type(w) is not Q:
                return False
            row,reading=rows[i]
            update(out,row,w)
            value+=w*reading
            if i>=len(known):
                value+=sign*abs(w)*measurements[i-len(known)].radius
        if out!=q or value!=end:
            return False
    return True


@dataclass(frozen=True)
class Sensor:
    row:dict
    radius:Q
    cost:int


def tolerance_plan(n,known,target,sensors,tolerance,*,max_visits=20000):
    """Least cost of a verifiable reading-independent linear error certificate."""
    from heapq import heappop,heappush
    tolerance=numeric(tolerance)
    if tolerance<0 or len(sensors)>14 or not 1<=max_visits<=20000:
        raise ValueError("planner bound")
    if any(type(s.cost) is not int or s.cost<1 or numeric(s.radius)<0 for s in sensors):
        raise ValueError("invalid radius or cost")
    base=tuple((r,0) for r in known)
    q=[(0,())]
    visits=0
    while q and visits<max_visits:
        fee,indices=heappop(q)
        visits+=1
        observations=[Observation(sensors[i].row,0,sensors[i].radius) for i in indices]
        bound=lin_bounds(n,base,target,observations)
        if bound.status=="outer" and bound.high<=tolerance:
            if not verify_sides(n,base,target,observations,bound):
                raise ArithmeticError("tolerance proof not verified")
            return "planned",fee,indices,bound.high,visits
        for i in range(indices[-1]+1 if indices else 0,len(sensors)):
            heappush(q,(fee+sensors[i].cost,(*indices,i)))
    return ("resource_bound" if q else "unattainable"),None,(),None,visits


def sparse_tolerance_plan(n,known,target,sensors,tolerance,*,max_visits=20000):
    """Search each independent representation once rather than each portfolio."""
    from heapq import heappop,heappush
    from linear_measure import problem, Measurement
    tolerance=numeric(tolerance)
    if tolerance<0 or len(sensors)>14 or not 1<=max_visits<=20000:
        raise ValueError("planner bound")
    rad=tuple(numeric(x.radius) for x in sensors)
    if any(v<0 for v in rad):
        raise ValueError("negative noise")
    goal,data=problem(n,known,target,tuple(Measurement(s.row,s.cost) for s in sensors))
    exact=tuple((r,0) for r in known)
    if not goal:
        return "planned",0,(),Q(0),0

    fronts={}
    for i,(r,cost) in enumerate(data):
        if not r:
            continue
        scale=r[min(r)]
        key=tuple((j,a/scale) for j,a in sorted(r.items()))
        fronts.setdefault(key,[]).append((cost,rad[i]/abs(scale),i))
    active=[]
    for bank in fronts.values():
        best=None
        for _,err,i in sorted(bank):
            if best is None or err<best:
                active.append(i)
                best=err
    active.sort()
    if residual(goal,span(data[i][0] for i in active)):
        return "unattainable",None,(),None,0
    queue=[(0,(),{})]
    visits=0
    while queue and visits<max_visits:
        fee,ii,bas=heappop(queue)
        visits+=1
        if not residual(goal,bas):
            obs=tuple((sensors[i].row,0) for i in ii)
            row_set=exact+obs
            p=solve(n,row_set,target)
            if p.status!="proved" or not verify(n,row_set,target,p):
                raise ArithmeticError("tolerance representation failed")
            width=sum((abs(w)*rad[ii[j-len(exact)]] for j,w in p.weights if j>=len(exact)),Q(0))
            if width<=tolerance:
                return "planned",fee,ii,width,visits
            # A superset could contain a better certificate, but the needed basis
            # will be explored separately without these unnecessary rows.
            continue
        for i in active:
            if ii and ii[-1]>=i:
                continue
            p=insert(bas,data[i][0])
            if p is not bas:
                heappush(queue,(fee+data[i][1],(*ii,i),p))
    return ("resource_bound" if queue else "unattainable"),None,(),None,visits

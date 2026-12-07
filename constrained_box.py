"""Proof-checked inequality constrained bivariate minimization."""
from dataclasses import dataclass
from fractions import Fraction as Q
from heapq import heappush,heappop
from box2d import bernstein,evaluate,half_matrix,low,split,validated


@dataclass(frozen=True)
class Constrained:
    status:str
    lower:Q|None
    upper:Q|None
    point:tuple|None
    leaves:tuple
    splits:int


def _problem(terms,rect,guards):
    p,b=validated(terms,rect)
    if len(guards)>6:
        raise ValueError("up to six nonstrict polynomial guards")
    return p,b,tuple(validated(g,b)[0] for g in guards)


def stable(m):
    return tuple(max(max(q) for q in v)>=0 for v in m)


def feasible(x,guards):
    return all(evaluate(g,*x)>=0 for g in guards)


def seek(terms,rect,guards,*,tol=Q(1,10000),budget=128,seeds=()):
    p,b,cs=_problem(terms,rect,guards)
    if not 1<=budget<=512 or not 0<tol<=1 or len(seeds)>32:
        raise ValueError("bounded constrained attempt")
    mats=tuple(bernstein(g,b) for g in cs)
    root=(bernstein(p,b),mats)
    frontier=[]
    rest={}
    best=None
    point=None
    def update(x):
        nonlocal best,point
        if feasible(x,cs):
            v=evaluate(p,*x)
            if best is None or v<best:
                best,point=v,tuple(x)
    for at in seeds:
        if len(at)!=2 or not all(type(v) in (int,Q) and lo<=v<=hi for (lo,hi),v in zip(b,at)):
            raise ValueError("seed outside box")
        update(at)
    for x in b[0]:
        for y in b[1]:
            update((x,y))
    def insert(path,b,base,mats):
        if not all(stable(mats)):
            rest[path]="excluded"
        else:
            update(tuple(sum(x)/2 for x in b))
            heappush(frontier,(low(base),path,b,base,mats))
    insert((),b,*root)
    steps=0
    while steps<budget and frontier:
        view=frontier[0]
        if best is not None and best-view[0]<=tol:
            break
        _,path,d,y,v=heappop(frontier)
        k=int(d[1][1]-d[1][0]>d[0][1]-d[0][0])
        xx=split(d,k)
        yy=half_matrix(y,k)
        total=[half_matrix(q,k) for q in v]
        for i in (0,1):
            insert((*path,(k,i)),xx[i],yy[i],tuple(g[i] for g in total))
        steps+=1
    if not frontier:
        state="infeasible"
        lower=None
    else:
        lower=frontier[0][0]
        state="feasibility_unknown" if best is None else "enclosed" if best-lower<=tol else "budget"
    return Constrained(state,lower,best,point,tuple(sorted((*rest.items(),
                          *((path,"bound") for t,path,d,p,q in frontier)))),steps)


def check(terms,rect,guards,result,*,tol=Q(1,10000)):
    p,root,cs=_problem(terms,rect,guards)
    seen=result.leaves
    if not 1<=len(seen)<=513 or len({p for p,r in seen})!=len(seen) or result.splits!=len(seen)-1:
        return False
    lowers=[]
    visited=False
    def rec(b,entries,k):
        nonlocal visited
        if result.point is not None and all(a<=z<=d for (a,d),z in zip(b,result.point)):
            k_contains=True
        else:
            k_contains=False
        if len(entries)==1 and len(entries[0][0])==k:
            fixed=entries[0][1]
            if fixed=="excluded":
                return not k_contains and not all(stable(tuple(bernstein(g,b) for g in cs)))
            if fixed!="bound":
                return False
            if k_contains:
                visited=True
            lowers.append(low(bernstein(p,b)))
            return True
        if not all(len(j)>k for j,r in entries):
            return False
        axis=entries[0][0][k][0]
        if axis not in (0,1) or any(j[k] not in ((axis,0),(axis,1)) for j,r in entries):
            return False
        for j,x in enumerate(split(b,axis)):
            branch=tuple((v,r) for v,r in entries if v[k][1]==j)
            if not branch or not rec(x,branch,k+1):
                return False
        return True
    try:
        if not rec(root,seen,0):
            return False
    except (ValueError,TypeError,IndexError,RecursionError):
        return False
    l=min(lowers) if lowers else None
    if result.lower!=l:
        return False
    if result.point is None:
        return result.upper is None and result.status==("feasibility_unknown" if lowers else "infeasible")
    q=result.point
    if not visited or len(q)!=2 or not feasible(q,cs) or evaluate(p,*q)!=result.upper:
        return False
    return l is not None and l<=result.upper and result.status==(
                  "enclosed" if result.upper-l<=tol else "budget")

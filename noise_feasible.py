"""Exact feasibility (separate from goal bounds) of noisy rational observations."""
from dataclasses import dataclass
from fractions import Fraction as Q
from linear_goal import check_growth,dot,numeric,parse,update


@dataclass(frozen=True)
class Feasible:
    status:str
    witness:tuple=()
    contradiction:tuple=()
    visits:int=0
    lower:Q|None=None
    upper:Q|None=None
    lower_certificate:tuple=()
    upper_certificate:tuple=()
    endpoints:tuple=()


def inequalities(n,known,obs):
    rows,_=parse(n,tuple(known)+tuple((x.row,x.reading) for x in obs),{})
    radii=(Q(0),)*len(known)+tuple(numeric(x.radius) for x in obs)
    if any(x<0 for x in radii):
        raise ValueError("negative radius")
    return tuple(({i:s*c for i,c in row.items()},s*b+delta)
                 for (row,b),delta in zip(rows,radii) for s in (1,-1))


def fme(n,known,observations,*,cap=30000,keep=None):
    """Fourier-Motzkin with explicit witnesses and a conservative work bound."""
    if not 1<=cap<=60000:
        raise ValueError("finite elimination budget required")
    orig=inequalities(n,known,observations)
    state=[(a,b,{i:Q(1)}) for i,(a,b) in enumerate(orig)]
    history=[]
    if keep is not None and (type(keep) is not int or not 0<=keep<n):
        raise ValueError("invalid kept variable")
    rest=set(range(n))
    if keep is not None:
        rest.remove(keep)
    work=0
    while True:
        merged={}
        for row,rhs,provenance in state:
            if not row:
                if rhs<0:
                    return Feasible("infeasible",contradiction=tuple(sorted(provenance.items())),
                                    visits=work)
                continue
            d=abs(row[min(row)])
            coeff=tuple((i,v/d) for i,v in sorted(row.items()))
            key=rhs/d
            new={i:v/d for i,v in provenance.items()}
            check_growth(key,*new.values(),*(v for i,v in coeff))
            if coeff not in merged or key<merged[coeff][0]:
                merged[coeff]=(key,new)
        state=[(dict(row),b,w) for row,(b,w) in merged.items()]
        if not rest:
            break
        def effort(i):
            u=sum(row.get(i,0)>0 for row,b,w in state)
            l=sum(row.get(i,0)<0 for row,b,w in state)
            return u*l,u+l,i
        k=min(rest,key=effort)
        rest.remove(k)
        history.append((k,state))
        pos,neg,zero=[],[],[]
        for s in state:
            v=s[0].get(k,0)
            (pos if v>0 else neg if v<0 else zero).append(s)
        state=list(zero)
        for a,b,c in pos:
            for x,y,z in neg:
                work+=1
                if work>cap:
                    return Feasible("resource_bound",visits=work-1)
                p,m=a[k],-x[k]
                v={i:vv*m for i,vv in a.items() if i!=k}
                w={i:vv*m for i,vv in c.items()}
                update(v,{i:vv for i,vv in x.items() if i!=k},p)
                update(w,z,p)
                rhs=b*m+y*p
                check_growth(rhs,*v.values(),*w.values())
                state.append((v,rhs,w))
    def extension(start):
        result=dict(start)
        for i,rows in reversed(history):
            low=high=None
            for row,rhs,_ in rows:
                a=row.get(i,0)
                if not a:
                    continue
                b=(rhs-dot(row,result))/a
                if a>0:
                    high=b if high is None else min(high,b)
                else:
                    low=b if low is None else max(low,b)
            if low is not None and high is not None and low>high:
                raise ArithmeticError("back-substitution conflict")
            result[i]=low if low is not None else high if high is not None else Q(0)
            check_growth(result[i])
        return tuple(result[i] for i in range(n))
    if keep is None:
        return Feasible("feasible",extension({}),visits=work)
    lo=hi=None
    lc=hc={}
    for row,rhs,w in state:
        a=row[keep]
        if a>0 and (hi is None or rhs/a<hi):
            hi,hc=rhs/a,{i:v/a for i,v in w.items()}
        if a<0 and (lo is None or rhs/a>lo):
            lo,lc=rhs/a,{i:-v/a for i,v in w.items()}
    if lo is not None and hi is not None and lo>hi:
        combined=dict(lc)
        update(combined,hc,1)
        return Feasible("infeasible",contradiction=tuple(sorted(combined.items())),visits=work)
    ep=tuple(extension({keep:b}) if b is not None else None for b in (lo,hi))
    sample=next((x for x in ep if x is not None),None)
    if sample is None:
        sample=extension({keep:Q(0)})
    return Feasible("projected",sample,visits=work,lower=lo,upper=hi,
                    lower_certificate=tuple(sorted(lc.items())),
                    upper_certificate=tuple(sorted(hc.items())),endpoints=ep)


def verify_feasible(n,known,obs,result):
    rows=inequalities(n,known,obs)
    if result.status=="feasible":
        if len(result.witness)!=n or any(type(x) is not Q for x in result.witness):
            return False
        point=dict(enumerate(result.witness))
        return all(dot(a,point)<=b for a,b in rows)
    if result.status!="infeasible":
        return False
    combined={}
    rhs=Q(0)
    for i,w in result.contradiction:
        if type(i) is not int or not 0<=i<len(rows) or type(w) is not Q or w<0:
            return False
        a,b=rows[i]
        update(combined,a,w)
        rhs+=w*b
    return not combined and rhs<0


def project_goal(n,known,obs,goal,*,cap=30000):
    """Project a linear expression by retaining one new coordinate."""
    (_,q)=parse(n,(),goal)
    ext=tuple(known)+(({**{i:-a for i,a in q.items()},n:1},0),)
    return fme(n+1,ext,obs,cap=cap,keep=n)


def check_projected(n,known,obs,goal,result):
    from dataclasses import replace
    _,q=parse(n,(),goal)
    ext=tuple(known)+(({**{i:-a for i,a in q.items()},n:1},0),)
    if result.status=="infeasible":
        return verify_feasible(n+1,ext,obs,result)
    if result.status!="projected" or not verify_feasible(n+1,ext,obs,
                                                         replace(result,status="feasible")):
        return False
    rows=inequalities(n+1,ext,obs)
    for s,y,wts,p in ((-1,result.lower,result.lower_certificate,result.endpoints[0]),
                      (1,result.upper,result.upper_certificate,result.endpoints[1])):
        if y is None:
            continue  # One-sided absence is not a claimed unboundedness certificate.
        co={}
        b=Q(0)
        for i,w in wts:
            if type(i) is not int or not 0<=i<len(rows) or type(w) is not Q or w<0:
                return False
            a,k=rows[i]
            update(co,a,w)
            b+=w*k
        if co!={n:Q(s)} or b!=s*y or not p or p[-1]!=y:
            return False
        if not verify_feasible(n+1,ext,obs,Feasible("feasible",p)):
            return False
    return True

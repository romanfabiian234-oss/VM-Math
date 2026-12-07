"""Compare pivot policies while preserving exact rational certificates."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q
from linear_goal import Claim,check_growth,dot,parse,update,verify


@dataclass(frozen=True)
class Result:
    claim:Claim
    update_terms:int
    projected_fill:int
    peak_nonzero:int
    coefficient_bits:int
    selector_calls:int


def bits(c):
    y=Q(c)
    return max(y.numerator.bit_length(),y.denominator.bit_length())


def screen(rows):
    degrees=Counter(a for lhs,rhs,p in rows for a in lhs)
    out=[]
    for i,(a,b,w) in enumerate(rows):
        out.extend((i,j,(len(a)-1)*(degrees[j]-1),len(a),degrees[j],bits(v),
                    len(w),int(abs(v)==1)) for j,v in a.items())
    return out


def shadow(rows,i,j):
    """Immediate prospective fill and rational coefficient width. No model use."""
    a,b,w=rows[i]
    d=a[j]
    pure=terms=width=0
    for k,(x,y,z) in enumerate(rows):
        if k==i or j not in x:
            continue
        flag=-x[j]/d
        v=dict(x)
        update(v,a,flag)
        pure+=len(set(v)-x.keys())
        terms+=len(a)+len(w)
        width=max(width,*(bits(vv) for vv in v.values()),bits(y+flag*b))
    return pure,terms,width


def structural_fill(rows,i,j):
    base=set(rows[i][0])
    base.discard(j)
    return sum(len(base-set(a)) for k,(a,b,w) in enumerate(rows) if k!=i and j in a)


def chooser(rows,mode,model=None):
    cand=screen(rows)
    if mode=="fixed":
        return min(cand,key=lambda x:(x[1],x[0]))[:2]
    shortlist=sorted(cand,key=lambda x:(x[2],x[5],x[0],x[1]))
    if mode=="markowitz":
        return shortlist[0][:2]
    if mode=="tallest":
        return min(cand,key=lambda x:(x[5],x[2],x[0],x[1]))[:2]
    small=shortlist[:12]
    if mode=="lookahead":
        return min(small,key=lambda x:shadow(rows,*x[:2]))[:2]
    if mode=="structure":
        return min(small,key=lambda x:(structural_fill(rows,*x[:2]),x[5],x[2]))[:2]
    if mode=="learned":
        return min(small,key=lambda x:(model(x,rows),x[2],x[0],x[1]))[:2]
    raise ValueError("unknown pivot selection")


def solve_pivot(n,data,query,*,mode="fixed",model=None,observer=None,verified=True):
    normalize,goal=parse(n,data,query)
    rows=[(a,b,{i:Q(1)}) for i,(a,b) in enumerate(normalize)]
    plan=[]
    work=potential=0
    peak=sum(len(a) for a,b,w in rows)
    width=0
    while rows:
        bad=next(((b,w) for a,b,w in rows if not a and b),None)
        if bad:
            b,w=bad
            result=Claim("inconsistent",b,tuple(sorted(w.items())))
            break
        rows=[(a,b,w) for a,b,w in rows if a]
        if not rows:
            break
        if observer is not None:
            observer(rows)
        i,j=chooser(rows,mode,model)
        a,b,w=rows.pop(i)
        p=a[j]
        a={k:v/p for k,v in a.items()}
        b/=p
        w={k:v/p for k,v in w.items()}
        plan.append((j,a,b,w))
        live=sum(len(x) for x,y,z in rows)
        peak=max(peak,live)
        for k,(x,y,z) in enumerate(rows):
            if j not in x:
                continue
            fac=-x[j]
            m=dict(x)
            new=dict(z)
            update(m,a,fac)
            update(new,w,fac)
            val=y+b*fac
            check_growth(val,*m.values(),*new.values())
            width=max(width,bits(val),*(bits(q) for q in m.values()),
                      *(bits(q) for q in new.values()))
            work+=len(a)+len(w)
            potential+=len(set(m)-x.keys())
            rows[k]=(m,val,new)
            live+=len(m)-len(x)
            peak=max(peak,live)
    if not rows:
        v=dict(goal)
        offset=Q(0)
        used={}
        for j,a,b,w in plan:
            x=v.get(j)
            if x is not None:
                update(v,a,-x)
                update(used,w,x)
                offset+=x*b
        gather=min(v,default=None)
        def sample(second):
            result={} if gather is None else {gather:Q(int(second))}
            for i,lhs,rhs,co in reversed(plan):
                result[i]=rhs-dot(lhs,result)
            return tuple(result.get(h,Q(0)) for h in range(n))
        qa=sample(False)
        if gather is None:
            result=Claim("proved",offset,tuple(sorted(used.items())),(qa,))
        else:
            result=Claim("underdetermined",samples=(qa,sample(True)))
    if verified and not verify(n,data,query,result):
        raise ArithmeticError("pivot certificate failed")
    return Result(result,work,potential,peak,width,len(plan))

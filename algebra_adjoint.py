"""Store row operations; reconstruct only the required proof in reverse."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q
from math import lcm
from typing import Callable
from linear_goal import Claim,dot,parse,update,verify,verify_batch
from algebra_integer import combine


@dataclass(frozen=True)
class Adjoint:
    claim:Claim
    divs:int
    saved_factors:int
    peak_bits:int


@dataclass(frozen=True)
class AdjointPlan:
    n:int
    equations:tuple
    solve_once:Callable[[dict],Claim]
    divs:int
    saved_factors:int
    peak_bits:int

    def answer(self,goal):
        claim=self.solve_once(goal)
        if not verify(self.n,self.equations,goal,claim):
            raise ArithmeticError("adjoint original-row witness failed")
        return claim

    def many(self,goals):
        goals=tuple(goals)
        if not 1<=len(goals)<=64:
            raise ValueError("bounded batch")
        claims=tuple(self.solve_once(q) for q in goals)
        if not all(verify_batch(self.n,self.equations,tuple(zip(goals,claims)))):
            raise ArithmeticError("adjoint batch witness failed")
        return claims


def prepare_adjoint(n,data):
    data=tuple((dict(a),b) for a,b in data)
    ow,_=parse(n,data,{})
    scales={}
    rows=[]
    for i,(a,b) in enumerate(ow):
        u=lcm(b.denominator,*(x.denominator for x in a.values()))
        scales[i]=u
        rows.append((i,{j:int(x*u) for j,x in a.items()},int(b*u)))
    saved=[]
    piv=[]
    divs=0
    width=0
    prev=1
    def recover(working):
        work=dict(working)
        for src,p,p0,ops in reversed(saved):
            delta=Q(0)
            for rid,k in ops:
                if rid in work:
                    before=work[rid]/p0
                    work[rid]=before*p
                    delta-=before*k
            if delta:
                work[src]=work.get(src,Q(0))+delta
        return tuple((i,work[i]*scales[i]) for i in sorted(work) if work[i])
    def sealed(fn):
        return AdjointPlan(n,data,fn,divs,sum(len(x[3]) for x in saved),width)
    while rows:
        bad=next(((rid,b) for rid,a,b in rows if not a and b),None)
        if bad:
            rid,b=bad
            contradiction=Claim("inconsistent",Q(b),recover({rid:Q(1)}))
            def inconsistent(goal):
                parse(n,(),goal)
                return contradiction
            return sealed(inconsistent)
        rows=[(rid,a,b) for rid,a,b in rows if a]
        if not rows:
            break
        count=Counter(i for rid,a,b in rows for i in a)
        i,j=min(((i,j) for i,(rid,a,b) in enumerate(rows) for j in a),
                key=lambda p:((len(rows[p[0]][1])-1)*(count[p[1]]-1),
                              abs(rows[p[0]][1][p[1]]).bit_length(),p[0],p[1]))
        rid,a,b=rows.pop(i)
        p=a[j]
        piv.append((rid,j,a,b))
        rest=dict(a)
        rest.pop(j)
        ops=[]
        for u,(r,c,v) in enumerate(rows):
            k=c.get(j,0)
            mat=dict(c)
            mat.pop(j,None)
            touch=rest if k else {}
            comb=combine(mat,touch,p,k,prev)
            val,rem=divmod(p*v-k*b,prev)
            if rem:
                raise ArithmeticError("non-exact integer transformation")
            divs+=len(mat.keys()|touch.keys())+1
            width=max(width,abs(val).bit_length(),*(abs(x).bit_length() for x in comb.values()))
            if width>2048:
                raise OverflowError("integer resource bound")
            rows[u]=(r,comb,val)
            ops.append((r,k))
        saved.append((rid,p,prev,tuple(ops)))
        prev=p
    base=None
    def answer(goal):
        nonlocal base
        _,q=parse(n,(),goal)
        left=dict(q)
        value=Q(0)
        cert={}
        for rid,col,a,b in piv:
            f=left.get(col,0)/Q(a[col])
            if f:
                update(left,a,-f)
                value+=f*b
                cert[rid]=f
        free=min(left,default=None)
        def sample(other):
            v={} if other is None else {other:Q(1)}
            for rid,col,a,b in reversed(piv):
                v[col]=(b-dot(a,v))/a[col]
            return tuple(v.get(k,Q(0)) for k in range(n))
        if base is None:
            base=sample(None)
        if free is not None:
            return Claim("underdetermined",samples=(base,sample(free)))
        return Claim("proved",value,recover(cert),(base,))
    return sealed(answer)


def adjoint(n,data,target):
    plan=prepare_adjoint(n,data)
    claim=plan.answer(target)
    return Adjoint(claim,plan.divs,plan.saved_factors,plan.peak_bits)

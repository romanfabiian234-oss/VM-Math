"""Fraction-free elimination with exact original-row witness reconstruction."""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import lcm
from linear_goal import Claim,dot,parse,update,verify
from algebra_pivot import chooser


@dataclass(frozen=True)
class IntegerResult:
    claim:Claim
    exact_divisions:int
    peak_bits:int
    pivots:int


def combine(x,y,p,k,prev):
    out={}
    for j in x.keys()|y.keys():
        q,r=divmod(p*x.get(j,0)-k*y.get(j,0),prev)
        if r:
            raise ArithmeticError("fraction-free division was not exact")
        if q:
            out[j]=q
    return out


def integer_solve(n,data,target,*,mode="markowitz"):
    original,q=parse(n,data,target)
    work=width=0
    rows=[]
    pivots=[]
    prev=1
    for i,(x,y) in enumerate(original):
        u=lcm(y.denominator,*(v.denominator for v in x.values()))
        rows.append(({j:int(v*u) for j,v in x.items()},int(y*u),{i:u}))
    def done(out):
        if not verify(n,data,target,out):
            raise ArithmeticError("integer solver proof failed")
        return IntegerResult(out,work,width,len(pivots))
    while rows:
        bad=next(((y,z) for x,y,z in rows if not x and y),None)
        if bad:
            val,w=bad
            return done(Claim("inconsistent",Q(val),tuple((i,Q(a)) for i,a in sorted(w.items()))))
        rows=[(x,y,z) for x,y,z in rows if x]
        if not rows:
            break
        i,j=chooser(rows,mode)
        a,b,c=rows.pop(i)
        d=a[j]
        pivots.append((j,a,b,c))
        low=dict(a)
        low.pop(j)
        for k,(x,y,z) in enumerate(rows):
            rest=dict(x)
            factor=rest.pop(j,0)
            mat=combine(rest,low if factor else {},d,factor,prev)
            hist=combine(z,c if factor else {},d,factor,prev)
            val,rem=divmod(d*y-factor*b,prev)
            if rem:
                raise ArithmeticError("fractional augmented entry")
            work+=len(rest.keys()|(low.keys() if factor else set()))+len(z.keys()|(c.keys() if factor else set()))+1
            width=max(width,abs(val).bit_length(),*(abs(v).bit_length() for v in mat.values()),
                       *(abs(v).bit_length() for v in hist.values()))
            if width>2048:
                raise OverflowError("intermediate integer bit cap")
            rows[k]=(mat,val,hist)
        prev=d
    todo=dict(q)
    response=Q(0)
    coeff={}
    for j,a,b,w in pivots:
        if j not in todo:
            continue
        f=todo[j]/a[j]
        update(todo,a,-f)
        update(coeff,w,f)
        response+=f*b
    free=min(todo,default=None)
    def sample(second):
        r={} if free is None else {free:Q(int(second))}
        for j,a,b,w in reversed(pivots):
            r[j]=(b-dot(a,r))/a[j]
        return tuple(r.get(i,Q(0)) for i in range(n))
    if free is not None:
        return done(Claim("underdetermined",samples=(sample(False),sample(True))))
    return done(Claim("proved",response,tuple(sorted(coeff.items())),(sample(False),)))

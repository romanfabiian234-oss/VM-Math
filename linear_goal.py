"""Certificate for a specific rational linear quantity, with global consistency."""
from dataclasses import dataclass
from fractions import Fraction

Q = Fraction


@dataclass(frozen=True)
class Claim:
    status: str
    answer: Q | None = None
    weights: tuple = ()
    samples: tuple = ()
    work: int = 0


def update(to, src, a):
    for k,v in src.items():
        w = to.get(k,0)+a*v
        if w:
            to[k]=w
        else:
            to.pop(k,None)


def dot(lhs,rhs):
    return sum((c*rhs.get(i,0) for i,c in lhs.items()),Q(0))


def numeric(v):
    if type(v) not in (int,Q) or max(Q(v).numerator.bit_length(),Q(v).denominator.bit_length())>128:
        raise ValueError("bounded rational coefficients required")
    return Q(v)


def parse(n, rows, query):
    if type(n) is not int or not 1<=n<=256 or len(rows)>384:
        raise ValueError("bounded linear problem required")
    def norm(vec):
        if len(vec)>n:
            raise ValueError("invalid coefficient count")
        if any(type(i) is not int or not 0<=i<n for i in vec):
            raise ValueError("invalid variable")
        return {i:numeric(v) for i,v in vec.items() if numeric(v)}
    return tuple((norm(x),numeric(y)) for x,y in rows),norm(query)


def groups(rows,n):
    parent=list(range(n))
    def root(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    for a,_ in rows:
        if a:
            i=min(a)
            for j in a:
                parent[root(j)]=root(i)
    gs={}
    for i,(a,_) in enumerate(rows):
        g=root(min(a)) if a else -1
        gs.setdefault(g,[]).append(i)
    return tuple(gs.values())


def check_growth(*scalars):
    if any(max(Q(c).numerator.bit_length(),Q(c).denominator.bit_length())>2048
           for c in scalars):
        raise OverflowError("linear intermediate bound")


def reduce_row(row,rhs,weight,pivots):
    work=0
    for i in sorted(pivots):
        k=row.get(i)
        if not k:
            continue
        old,val,co=pivots[i]
        update(row,old,-k)
        update(weight,co,-k)
        rhs-=k*val
        check_growth(rhs,*row.values(),*weight.values())
        work+=1
    return rhs,work


class Prepared:
    """Reusable exact elimination state for successive questions on one theory."""
    def __init__(self,n,equations,*,split=True):
        rows,_=parse(n,equations,{})
        self.n=n
        self.pivots={}
        self.work=0
        self.conflict=None
        self.feasible=None
        for idx in groups(rows,n) if split else (range(len(rows)),):
            pivots={}
            for k in idx:
                coeff,b=rows[k]
                row=dict(coeff)
                weight={k:Q(1)}
                b,steps=reduce_row(row,b,weight,pivots)
                self.work+=steps
                if not row:
                    if b:
                        self.conflict=Claim("inconsistent",b,tuple(sorted(weight.items())),
                                            work=self.work)
                        return
                    continue
                ix=min(row)
                d=row[ix]
                new=({j:v/d for j,v in row.items()},b/d,{j:v/d for j,v in weight.items()})
                check_growth(new[1],*new[0].values(),*new[2].values())
                pivots[ix]=new
            self.pivots.update(pivots)

    def sample(self,free=None):
        out={} if free is None else {free:Q(1)}
        for x in sorted(self.pivots,reverse=True):
            row,b,_=self.pivots[x]
            out[x]=b-dot(row,out)
            check_growth(out[x])
        return tuple(out.get(k,Q(0)) for k in range(self.n))

    def answer(self,query):
        _,q=parse(self.n,(),query)
        if self.conflict is not None:
            return self.conflict
        if self.feasible is None:
            self.feasible=self.sample()
        remains=dict(q)
        used={}
        constant,steps=reduce_row(remains,Q(0),used,self.pivots)
        if not remains:
            return Claim("proved",-constant,tuple(sorted((i,-w) for i,w in used.items())),
                         (self.feasible,),self.work+steps)
        return Claim("underdetermined",samples=(self.feasible,self.sample(min(remains))),
                     work=self.work+steps)


def solve(n,equations,query,*,split=True):
    return Prepared(n,equations,split=split).answer(query)


def verify(n,equations,query,claim):
    rows,q=parse(n,equations,query)
    return verify_normalized(n,rows,q,claim,{})


def verify_batch(n,equations,pairs):
    """Share full-system feasibility checks only on identical rational witnesses."""
    if len(pairs)>512:
        raise ValueError("too many claims")
    rows,_=parse(n,equations,{})
    seen={}
    return tuple(verify_normalized(n,rows,parse(n,(),q)[1],claim,seen)
                 for q,claim in pairs)


def verify_normalized(n,rows,q,claim,seen):
    def valid(s):
        if not isinstance(s,tuple) or len(s)!=n or any(type(v) is not Q for v in s):
            return False
        if s not in seen:
            a=dict(enumerate(s))
            seen[s]=all(dot(lhs,a)==rhs for lhs,rhs in rows)
        return seen[s]

    if claim.status=="underdetermined":
        if len(claim.samples)!=2 or not all(valid(s) for s in claim.samples):
            return False
        return dot(q,dict(enumerate(claim.samples[0]))) != dot(q,dict(enumerate(claim.samples[1])))
    if claim.status not in ("proved","inconsistent") or type(claim.answer) is not Q:
        return False
    rhs=Q(0)
    lhs={}
    for i,w in claim.weights:
        if type(i) is not int or not 0<=i<len(rows) or type(w) is not Q:
            return False
        a,b=rows[i]
        rhs+=w*b
        update(lhs,a,w)
    if claim.status=="inconsistent":
        return not lhs and rhs==claim.answer and rhs!=0
    return (len(claim.samples)==1 and lhs==q and rhs==claim.answer
            and valid(claim.samples[0]))

"""Certified ratio invariance under exact linear facts, using an explicit positive-denominator witness."""
from fractions import Fraction as F
from linear_goal import Prepared,parse,verify,dot,numeric

def envelope(n,equations,numerator,denominator,witness):
    e,a=parse(n,equations,numerator)
    _,b=parse(n,(),denominator)
    if len(witness)!=n:raise ValueError('invalid witness width')
    try:
        point=tuple(numeric(x) for x in witness)
    except (ValueError,ZeroDivisionError):raise ValueError('invalid rational witness')
    def at(xs):return dict(enumerate(xs))
    def feasible(xs):
        return all(dot(v,at(xs))==rhs for v,rhs in e) and dot(b,at(xs))>0
    if not feasible(point):
        return dict(status='invalid_or_nonpositive_witness')
    value=dot(a,at(point))/dot(b,at(point))
    goal={i:a.get(i,F(0))-value*b.get(i,F(0)) for i in a.keys()|b.keys()}
    prepared=Prepared(n,e)
    proof=prepared.answer(goal)
    if not verify(n,e,goal,proof):
        raise ValueError('exact goal certificate rejected')
    if proof.status=='proved':
        if proof.answer!=0:raise AssertionError('witness contradicts supposedly fixed ratio')
        return dict(status='proved',answer=value,proof=proof)
    if proof.status!='underdetermined':raise AssertionError('known feasible facts became infeasible')
    one,two=proof.samples
    d=tuple(y-x for x,y in zip(one,two,strict=True))
    base=dot(b,at(point));delta=dot(b,at(d))
    eps=min(F(1),base/(2*abs(delta))) if delta else F(1)
    other=tuple(x+eps*y for x,y in zip(point,d,strict=True))
    if not feasible(other):
        raise AssertionError('failed to build a second strictly positive witness')
    val2=dot(a,at(other))/dot(b,at(other))
    if val2==value:raise AssertionError('certified change did not alter ratio')
    return dict(status='underdetermined',values=(value,val2),witnesses=(point,other),proof=proof)

"""Verify a rational candidate for an extremal value; don't round a bracket."""
from dataclasses import dataclass
from fractions import Fraction as Q
from rational_sign import input_poly
from rational_extrema import reduce,subtract
from polynomial_region import region,check,Rule,Window


@dataclass(frozen=True)
class Optimal:
    status:str
    value:Q|None=None
    attainment:str|None=None


def test_value(num,den,lo,hi,proposed,*,which="min"):
    a,b=input_poly(num),input_poly(den)
    lo,hi=Q(lo),Q(hi)
    if type(proposed) not in (int,Q) or which not in ("min","max") or lo>hi:
        raise ValueError("exact rational candidate required")
    v=Q(proposed)
    if not b:
        return Optimal("empty_domain")
    if lo==hi:
        from rational_sign import value
        if not value(b,lo):
            return Optimal("empty_domain")
    w=Window(lo,hi,True,True)
    better=Rule(subtract(a,tuple(v*x for x in b)),b,"<" if which=="min" else ">")
    eq=Rule(better.numerator,b,"==")
    def audit(r):
        proof=region((r,),w)
        if proof.status!="exact" or not check((r,),w,proof):
            return None
        return any(proof.intervals) or any(proof.selected_roots)
    strictly_better=audit(better)
    if strictly_better is None:
        return Optimal("unresolved")
    if strictly_better:
        return Optimal("not_optimal")
    equal=audit(eq)
    if equal is None:
        return Optimal("unresolved")
    if equal:
        return Optimal("optimal",v,"attained")
    # Only missing denominator roots can be finite, unattained limits on this
    # closed interval. The reduced continuation does not reintroduce them as points.
    p,c=reduce(a,b)
    lim=Rule(subtract(p,tuple(v*x for x in c)),c,"==")
    extension=audit(lim)
    if extension is None:
        return Optimal("unresolved")
    if extension:
        return Optimal("optimal",v,"unattained")
    return Optimal("not_optimal")

"""Select a provable special case; otherwise keep the full partition."""
from dataclasses import dataclass
from fractions import Fraction as Q
from box2d import validated,seek,check as verify_partition
from box_convex import fast_min,verify_support
from box_quadratic import minimize,verify as verify_quadratic
from box_squares import certify,check as verify_squares


@dataclass(frozen=True)
class Routed:
    route:str
    status:str
    lo:Q
    hi:Q
    witness:tuple
    proof:object
    factor_rejected:bool=False


def choose(terms,rect,*,parts=None,offset=0,tol=Q(1,10000),budget=128):
    p,b=validated(terms,rect)
    if not 0<tol<=1 or not 1<=budget<=512:
        raise ValueError("bounded routed calculation")
    invalid=False
    if parts is not None:
        r=certify(p,b,parts,offset,tol=tol)
        if not verify_squares(p,b,parts,offset,r,tol=tol):
            raise ArithmeticError("invalid internal factor witness")
        if r.status=="enclosed":
            return Routed("given_factors",r.status,r.lo,r.hi,r.point,r)
        invalid=r.status=="different_polynomial"
    if all(i+j<=2 for i,j in p):
        independent=minimize(p,b)
        if not verify_quadratic(p,b,independent):
            raise ArithmeticError("quadratic witness failed")
        return Routed("quadratic","exact",independent.optimum,independent.optimum,
                      independent.point,independent,invalid)
    exact=fast_min(p,b,tol=tol,deep=True)
    if exact.status=="enclosed":
        if not verify_support(p,b,exact,tol=tol):
            raise ArithmeticError("convexity witness failed")
        return Routed("convex",exact.status,exact.lo,exact.hi,exact.point,exact,invalid)
    # Only the bounding algorithm can stop or exclude a region.
    generic=seek(p,b,method="bernstein",budget=budget,tol=tol)
    if not verify_partition(p,b,generic,"bernstein",tol=tol):
        raise ArithmeticError("coverage proof failed")
    return Routed("partition",generic.status,generic.lo,generic.hi,generic.witness,generic,invalid)

"""Removable holes, true poles, positive denominators and independent range values."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
import sympy as s
from time import perf_counter
from rational_extrema import rational_range,verify_range
from rational_sign_probe import coeff

x=s.symbols("x",real=True)


def main():
    totals=Counter()
    t=perf_counter()
    for seed in range(28000,28180):
        r=Random(seed)
        a=r.randrange(-3,4)
        h=r.randrange(-4,5)
        if seed%3==0:
            # f=k/(1+(x-a)^2): exact extrema independently from endpoints + a.
            c=s.Rational(r.choice((-7,-3,1,5)),r.randrange(1,7))
            top=c
            down=1+(x-a)**2
            if seed%2:
                top=top*(x-h)
                down=down*(x-h)
            got=rational_range(coeff(top),coeff(down),-5,5)
            assert verify_range(coeff(top),coeff(down),-5,5,got)
            expected=[c/(1+(-5-a)**2),c/(1+(5-a)**2),c]
            assert got.kind=="enclosed"
            assert s.Rational(got.minimum[0])<=min(expected)<=s.Rational(got.minimum[1])
            assert s.Rational(got.maximum[0])<=max(expected)<=s.Rational(got.maximum[1])
            assert bool(got.holes)==bool(seed%2)
            totals["finite"]+=1
        else:
            k=1 if seed%2 else 2
            p=(x-h)*r.choice((-3,7))
            q=(x-h)*(x-a)**k
            l=a if seed%5==0 else -6
            z=rational_range(coeff(p),coeff(q),l,6)
            assert verify_range(coeff(p),coeff(q),l,6,z)
            expr=s.cancel(p/q)
            vals=set()
            for side in ("+","-") if l<a else ("+",):
                v=s.limit(expr,x,a,dir=side)
                vals.add(1 if v==s.oo else -1)
            assert z.kind=="singular" and set(z.infinities)==vals
            totals["singular"]+=1
            totals["two_sided_unbounded"]+=len(vals)==2
            totals["removable_at_other_root"]+=bool(z.holes)
    return {"counts":totals,"wall_s":perf_counter()-t,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(main(),indent=2))

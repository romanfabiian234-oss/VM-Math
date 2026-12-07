"""Check extrema using exact algebraic critical values in independent SymPy."""
from fractions import Fraction as Q
from collections import Counter
from random import Random
import json
import resource
import sympy as s
from time import perf_counter
from polynomial_extrema import extrema,check_extrema

x=s.symbols("x",real=True)


def main():
    results={}
    for mode in ("surds","cluster","flat"):
        counts,times=Counter(),Counter()
        for seed in range(11380,11440):
            r=Random(seed)
            a,b=sorted(r.sample(range(-6,8),2))
            if mode=="surds":
                d=(x-r.randrange(-3,4))*(x*x-s.Rational(2+seed%5,3))
            elif mode=="cluster":
                e=s.Rational(1,2**(13+seed%5))
                d=(x-s.Rational(2,5))*(x-s.Rational(2,5)-e)*(x-1)
            else:
                d=(x-r.randrange(-3,4))**4*(x+2)
            p=s.integrate(d,x)+r.randrange(-8,9)
            p=s.Poly(p,x).as_expr()
            spoly=s.Poly(p,x)
            arr=tuple(Q(v) for v in reversed(spoly.all_coeffs()))
            vals=[p.subs(x,a),p.subs(x,b)]
            for z in s.polys.polytools.real_roots(s.Poly(d,x)):
                if a<z<b:
                    vals.append(s.simplify(p.subs(x,z)))
            # Every value is a rational or quadratic radical in this deliberately limited oracle.
            fmin=min(vals)
            fmax=max(vals)
            for key in ("horner","taylor"):
                t=perf_counter()
                z=extrema(arr,a,b,form=key)
                assert check_extrema(arr,a,b,z,form=key)
                times[key]+=perf_counter()-t
                assert s.Rational(z.minimum[0])<=fmin<=s.Rational(z.minimum[1])
                assert s.Rational(z.maximum[0])<=fmax<=s.Rational(z.maximum[1])
                counts[key+"_refinements"]+=z.refinements
                counts[key+"_exact_min"]+=z.minimum[0]==z.minimum[1]
            counts["independent_cases"]+=1
        results[mode]={"counts":counts,"s":times}
    return {"panels":results,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(main(),indent=2))

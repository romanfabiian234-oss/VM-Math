"""Test derivative-aware uncertainty bounds on unseen scales and critical forms."""
from collections import Counter
from fractions import Fraction as Q
import json
from random import Random
import resource
import sympy as s
from time import perf_counter
from polynomial_extrema import extrema,check_extrema
from rational_sign_probe import coeff,x


def run():
    data={}
    for mode in ("quartic","flat","cancellation"):
        counts,times=Counter(),Counter()
        for seed in range(17011,17071):
            r=Random(seed)
            a=s.Rational(r.randrange(-24,23),7)
            k=r.choice((1,5,11,37))
            if mode=="quartic":
                y=k*((x-a)**2-2)**2+r.randrange(-10,12)
                given=(a,a+s.sqrt(2),a-s.sqrt(2))
                lo,hi=-4,4
            elif mode=="flat":
                y=k*(x-a)**6-r.randrange(1,11)
                given=(a,)
                lo,hi=-5,5
            else:
                a+=10_000
                y=k*((x-a)**2-2)**2+r.randrange(-10,12)
                given=(a,a+s.sqrt(2),a-s.sqrt(2))
                lo,hi=9996,10004
            p=coeff(y)
            values=[s.simplify(y.subs(x,c)) for c in (*given,lo,hi) if lo<=c<=hi]
            for name in ("taylor","stationary") if seed%2 else ("stationary","taylor"):
                t=perf_counter()
                res=extrema(p,lo,hi,form=name)
                assert check_extrema(p,lo,hi,res,form=name)
                times[name]+=perf_counter()-t
                assert s.Rational(res.minimum[0])<=min(values)<=s.Rational(res.minimum[1])
                assert s.Rational(res.maximum[0])<=max(values)<=s.Rational(res.maximum[1])
                counts[name+"_splits"]+=res.refinements
            counts["cases"]+=1
        data[mode]={"counts":counts,"seconds":times}
    return {"panels":data,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

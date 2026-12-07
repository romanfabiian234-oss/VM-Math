"""Verify or reject candidate extremal values with exact algebraic witnesses."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from rational_sign import multiply
from optimal_value import test_value
from polynomial_extrema import extrema

def main():
    counts,t=Counter(),perf_counter()
    for seed in range(71100,71320):
        rng=Random(seed)
        k=rng.randrange(2,6)
        a=Q(rng.randrange(-8,9),5)
        b=Q(rng.randrange(-7,8),3)
        # f = (x² - k)² + a, min at irrational roots when k is not square.
        p=(k*k+a,0,-2*k,0,1)
        lo,hi=Q(-3),Q(3)
        n=extrema(p,lo,hi)
        assert n.minimum[0]<=a<=n.minimum[1]
        assert test_value(p,(1,),lo,hi,a).attainment=="attained"
        assert test_value(p,(1,),lo,hi,a+Q(1,97)).status=="not_optimal"
        assert test_value(p,(1,),lo,hi,a-Q(1,97)).status=="not_optimal"
        counts["irrational_critical_rational_min"]+=1
        c=(-b,1)
        pol=(b*b+a,-2*b,1)
        q=multiply(pol,c)
        w=test_value(q,c,-4,4,a)
        assert w.value==a and w.attainment=="unattained"
        counts["hole_attainment_separated"]+=1
        mx=test_value(tuple(-x for x in p),(1,),lo,hi,-a,which="max")
        assert mx.value==-a and mx.attainment=="attained"
        counts["verified_max"]+=1
    return {"counts":counts,"wall_s":perf_counter()-t,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(main(),indent=2))

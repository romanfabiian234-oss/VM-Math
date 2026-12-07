"""Exact near-coincident roots and holes, and explicit coefficient budgets."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from rational_sign import inequality,verify_certificate,multiply


def main():
    counts=Counter()
    t=perf_counter()
    for seed in range(17650,17698):
        r=Random(seed)
        a=r.randrange(-2,3)
        D=1<<(16+seed%5)
        bank=r.sample(range(1,28),6)
        n=(1,)
        d=(1,)
        rootset={}
        for k,j in enumerate(bank):
            rv=Q(a*D+j,D)
            atom=(-rv.numerator,rv.denominator)
            if k<4:
                n=multiply(n,atom)
                rootset[rv]="zero"
            if k>=2:
                d=multiply(d,atom)
                rootset[rv]="pole"
        n=multiply(n,(2,0,1))
        d=multiply(d,(3,0,1))
        got=inequality(n,d,">=",eps=Q(1,1<<28))
        assert verify_certificate(n,d,">=",got)
        for (root,kind),b in zip(sorted(rootset.items()),got.roots,strict=True):
            assert b.lo<root<b.hi and b.kind==kind
            assert got.selected_roots[got.roots.index(b)]==(kind=="zero")
            counts["closely_spaced_boundary_certificates"]+=1
        counts["full_systems"]+=1
        counts["max_splits"]=max(counts["max_splits"],got.splits)
    for k in range(5):
        try:
            inequality((1<<130|k,1),(1,),"<")
        except OverflowError:
            counts["coefficient_bound_refused"]+=1
        else:
            raise ArithmeticError("limit not respected")
    return {"counts":counts,"wall_s":perf_counter()-t,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(main(),indent=2))

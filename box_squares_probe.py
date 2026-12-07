"""Independently check proof-guided Rosenbrock-style valleys and a failed factorization."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from box_squares import certify,check,expanded
from box2d import seek,check as generic


def run():
    panels={}
    for shape in ("valley","wrong","outside"):
        out,seconds=Counter(),Counter()
        for seed in range(28911,28941):
            r=Random(seed)
            a=Q(r.randrange(-3,5),7)
            b=Q(r.randrange(-4,4),9)
            k=Q(r.randrange(2,8),4)
            rho=r.randrange(5,30)
            offset=Q(r.randrange(-21,23),4)
            if shape=="outside":
                a=Q(5,3)
            fs=[(1,{(1,0):1,(0,0):-a}),
                (rho,{(0,1):1,(2,0):-k,(0,0):-b})]
            box=((-1,1),(-1,1))
            coefficients=expanded(fs,offset)
            if shape=="wrong":
                fs[1]=(rho+1,fs[1][1])
            t=perf_counter()
            tagged=certify(coefficients,box,fs,offset)
            assert check(coefficients,box,fs,offset,tagged)
            seconds["squares"]+=perf_counter()-t
            out[tagged.status]+=1
            t=perf_counter()
            normal=seek(coefficients,box,budget=35)
            assert generic(coefficients,box,normal,"bernstein")
            seconds["general"]+=perf_counter()-t
            out["general_"+normal.status]+=1
            if shape=="valley":
                assert tagged.lo==tagged.hi==offset
                out["explicit_exact_zero"]+=1
            elif shape=="outside":
                assert tagged.lo>=offset+Q(4,9) and tagged.lo<=tagged.hi
            else:
                assert tagged.status=="different_polynomial"
        panels[shape]={"counts":out,"seconds":seconds}
    return {"panels":panels,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

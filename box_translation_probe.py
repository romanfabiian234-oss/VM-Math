"""Independent coordinate shifts establish which enclosures are numerically stable."""
from collections import Counter
from fractions import Fraction as Q
import json
from math import comb
import resource
from time import perf_counter
from box2d import seek,check
from box2d_probe import case


def move(poly,dx,dy):
    z={}
    for (i,j),v in poly.items():
        for k in range(i+1):
            for l in range(j+1):
                z[k,l]=z.get((k,l),0)+v*comb(i,k)*comb(j,l)*(-dx)**(i-k)*(-dy)**(j-l)
    return z


def run():
    rows={}
    for f in ("bowl","multi","saddle"):
        out,times=Counter(),Counter()
        for seed in range(48901,48919):
            p,b,base=case(seed,f)
            q=move(p,400,-700)
            box=((399,401),(-701,-699))
            for method in ("interval","centered","bernstein"):
                t=perf_counter()
                a=seek(p,b,method=method,budget=32,tol=Q(1,500))
                c=seek(q,box,method=method,budget=32,tol=Q(1,500))
                assert check(q,box,c,method,tol=Q(1,500))
                times[method]+=perf_counter()-t
                assert c.lo<=base<=c.hi and a.lo<=base<=a.hi
                fixed=(a.lo,a.hi,a.splits)==(c.lo,c.hi,c.splits)
                if method!="interval":
                    assert fixed
                out[method+"_invariant"]+=fixed
                out[method+"_shift_gap_micro"]+=float(c.hi-c.lo)*1e6
                out[method+"_shift_splits"]+=c.splits
            out["cases"]+=1
        rows[f]={"counts":out,"seconds":times}
    return {"panels":rows,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

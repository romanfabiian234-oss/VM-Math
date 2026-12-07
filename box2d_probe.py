"""Compare exact methods on generated systems whose true minima follow algebraically."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from box2d import seek,check


def plus(a,b):
    out=dict(a)
    for k,v in b.items():
        out[k]=out.get(k,0)+v
    return out


def mult(a,b):
    out={}
    for (i,j),u in a.items():
        for (k,l),v in b.items():
            key=(i+k,j+l)
            out[key]=out.get(key,0)+u*v
    return out


def sq(x):
    return mult(x,x)


def case(seed,family):
    r=Random(seed)
    c=Q(r.randrange(-5,5),8)
    d=Q(r.randrange(-4,5),7)
    b=Q(r.randrange(-9,9),3)
    a=r.choice((3,5,7))
    shift=300 if family=="shift" else 0
    box=((shift-1,shift+1),(-1,1))
    u={(1,0):1,(0,0):-(shift+c)}
    v={(0,1):1,(0,0):-d}
    if family=="bowl":
        p=plus(sq(plus(u,{k:a*w for k,w in v.items()})),sq(v))
        low=b
    elif family=="multi":
        p=plus(sq({(2,0):1,(0,0):-abs(c)}),sq({(0,2):1,(0,0):-abs(d)}))
        low=b
    elif family=="saddle":
        p={(1,1):Q(a)}
        low=b-a
    elif family=="shift":
        p=plus(sq(sq(u)),sq(sq(v)))
        low=b
    else:
        raise ValueError("family")
    return plus(p,{(0,0):b}),box,low


def run():
    ds={}
    for f in ("bowl","multi","saddle","shift"):
        counts,times=Counter(),Counter()
        for seed in range(21940,21958):
            p,box,truth=case(seed,f)
            for method in ("bernstein","interval") if seed%2 else ("interval","bernstein"):
                t=perf_counter()
                z=seek(p,box,method=method,tol=Q(1,1000),budget=45)
                assert check(p,box,z,method,tol=Q(1,1000))
                times[method]+=perf_counter()-t
                assert z.lo<=truth<=z.hi
                counts[method+"_"+z.status]+=1
                counts[method+"_splits"]+=z.splits
                counts[method+"_gap_micro"]+=float(z.hi-z.lo)*1e6
        ds[f]={"counts":counts,"wall":times}
    return {"panels":ds,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

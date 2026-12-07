"""Matched exact brackets with rational versus integer-form evaluation."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from rational_sign import isolate,multiply,scale_primitive,squarefree,sturm,variation


def main():
    panels={}
    for group in ("dyadic","tight","irregular"):
        times,counts=Counter(),Counter()
        for seed in range(81303,81363):
            r=Random(seed)
            p=(1,)
            if group=="dyadic":
                for i in range(-4,5):
                    p=multiply(p,(Q(i,2),1))
            elif group=="tight":
                a,b=Q(r.randrange(3,17),7),Q(1,1<<(seed%8+16))
                p=multiply(multiply((-a,1),(-(a+b),1)),(-r.randrange(2,23),0,1))
            else:
                p=tuple(r.randrange(-40,42) for _ in range(11))+(1,)
            p=squarefree(scale_primitive(p))
            ans={}
            for name in ("floatless_int","rational") if seed%2 else ("rational","floatless_int"):
                start=perf_counter()
                a=isolate(p,eps=Q(1,1<<16),homogeneous=name=="floatless_int")
                times[name]+=perf_counter()-start
                ans[name]=a
            assert ans["floatless_int"]==ans["rational"]
            intervals,visits=ans["floatless_int"]
            counts.update(matched=1,roots=len(intervals),splits=visits)
            seq=sturm(p)
            for j in range(5):
                x=Q(r.randrange(-20,30),r.randrange(1,77))
                assert variation(seq,x)==variation(seq,x,homogeneous=True)
        panels[group]={"counts":counts,"times_s":times}
    return {"panels":panels,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(main(),indent=2))

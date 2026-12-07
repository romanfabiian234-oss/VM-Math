"""Independently inspect sign changes with paired even factors and shared poles."""
from collections import Counter
from fractions import Fraction as Q
import json
from random import Random
import resource
from time import perf_counter
from rational_sign import multiply,squarefree,isolate,classify,OPS
from sturm_parity import parity_classify


def main():
    m=Counter()
    time=Counter()
    for seed in range(81100,81340):
        r=Random(seed)
        ids=r.sample(range(-8,10),4)
        p=(r.choice((-2,1)),)
        q=(r.choice((-7,3)),)
        for i in ids[:3]:
            for _ in range(1+seed%3):
                p=multiply(p,(-i,1))
        for i in ids[1:]:
            for _ in range(1+seed%4):
                q=multiply(q,(-i,1))
        if seed%8==0:
            p=()
        master=squarefree(multiply(p or (1,),q))
        inputs,n=isolate(master,homogeneous=True)
        op=list(OPS)[seed%6]
        t=perf_counter()
        fast=parity_classify(p,q,op,inputs)
        time["parity"]+=perf_counter()-t
        t=perf_counter()
        sampled=classify(p,q,op,inputs)
        time["sampling"]+=perf_counter()-t
        assert fast==sampled
        m.update(cases=1,roots=len(fast[0]),pole_count=sum(r.kind=="pole" for r in fast[0]))
    return {"counts":m,"seconds":time,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(main(),indent=2))

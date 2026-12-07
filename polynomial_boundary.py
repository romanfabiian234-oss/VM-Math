"""Independent semantic boundary audit for verified polynomial scopes."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import random
import resource
import time
from expression_eval import Unsupported
from polynomial_scope import solve


def cases(seed,n):
    r=random.Random(seed)
    for row in range(n):
        a=r.randint(2,45)
        b=r.choice([i for i in range(2,45) if a!=i])
        root=tuple(sorted(((Q(a),1),(Q(b),1))))
        w,v=r.sample("klmnpqrstuvwyz",2)
        yield "alpha_and_order",f"Let {w} be {a}. Let {v} be {b}. Solve (x-{w})*(x-{v})=0.",root
        yield "alpha_and_order",f"Let {v} be {b}. Let {w} be {a}. Solve (x-{w})*(x-{v})=0.",root
        yield "signed_and_repeated",f"Factor 7*(x+{a})**2*(x-{b}).",((Q(-a),2),(Q(b),1))
        yield "certified_large_fallback",f"Solve (x-{a+3_000_000})*(x+{b+4_000_000}) = 0.",((Q(-(b+4_000_000)),1),(Q(a+3_000_000),1))
        yield "derivative",f"Let f(t) be the first derivative of t**3/3-{a+b}*t**2/2+{a*b}*t. Solve f(x)=0.",root
        yield "irrational_incomplete",f"Solve (x-{a})*(x**2-2)=0.",None
        yield "nonreal_incomplete",f"Solve (x-{a})*(x**2+{b})=0.",None
        yield "singular_system",f"Suppose a+b={a}, 2*a+2*b={2*a}. Solve (x-a)*(x-b)=0.",None
        yield "inconsistent_system",f"Suppose a+b={a}, 2*a+2*b={2*a+1}. Solve (x-a)*(x-b)=0.",None
        yield "conflicting_assignment",f"Let k be {a}. Let k be {b}. Solve x-k=0.",None
        yield "target_bound",f"Suppose x={a}. Solve (x-{a})*(x-{b})=0.",None
        yield "removable_hole",f"Solve (x-{a})*(x-{b})/(x-{a})=0.",None
        yield "unknown_premise",f"Another requirement may be present. Solve (x-{a})*(x-{b})=0.",None
        yield "unknown_variable",f"Solve (x-{a})*(z-{b})=0.",None
        yield "division_by_zero",f"Let k be {a}/0. Solve (x-k)*(x-{b})=0.",None


def audit(seed=407993,n=64):
    start=time.process_time()
    counts={}
    for label,q,expected in cases(seed,n):
        c=counts.setdefault(label,Counter())
        c["n"]+=1
        try:
            scale,out,variable,_=solve(q,2)
            accepted=True
        except (Unsupported,ArithmeticError):
            accepted=False
            out=None
        if expected is None:
            c["unexpected_accept" if accepted else "correct_refusal"]+=1
        elif not accepted:
            c["unexpected_refusal"]+=1
        elif out==expected and (label!="signed_and_repeated" or (scale==7 and variable=="x")):
            c["correct"]+=1
        else:
            c["wrong"]+=1
    return {"seed":seed,"n_per_group":n,"groups":counts,"cpu_s":time.process_time()-start,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(),sort_keys=True,indent=2)+"\n")

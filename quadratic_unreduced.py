"""Cross-check fixed surd solver on arbitrary rational coefficients."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import random
import resource
import time
import sympy as s

from expression_eval import Unsupported
from quadratic_surds import quadratic,render


def run(allow_unreduced):
    rng=random.Random(9461)
    t=time.process_time()
    x=s.Symbol("x")
    totals={}
    for label,n in (("typical",240),("large",120)):
        c=Counter(n=n)
        for _ in range(n):
            lim=40 if label=="typical" else 70000
            a,b,d=(Q(rng.randint(-lim,lim),rng.randint(1,17)) for _ in range(3))
            if not a:a=Q(1)
            poly=s.Poly.from_list([s.Rational(v.numerator,v.denominator) for v in (a,b,d)],x)
            gold=poly.real_roots()
            q=f"Solve {render(a)}*x**2+{render(b)}*x+{render(d)}=0."
            try:
                kind,answer=quadratic(q,allow_unreduced)
            except Unsupported as err:
                c["refused"]+=1
                c[str(err)]+=1
                continue
            if kind=="rational":
                guess=[s.Rational(r.numerator,r.denominator) for r,m in answer for _ in range(m)]
            elif kind=="conjugate":
                u,v,e=answer
                c["unreduced"]+=int(isinstance(e,Q))
                guess=[s.sympify(u)-s.sympify(v)*s.sqrt(e),s.sympify(u)+s.sympify(v)*s.sqrt(e)]
            else:
                guess=[]
            c["right" if len(guess)==len(gold) and all(s.simplify(g-h)==0 for g,h in zip(guess,gold,strict=True)) else "wrong"]+=1
        totals[label]=c
    return {"panels":totals,"sympy":s.__version__,"cpu_s":time.process_time()-t,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps({'bounded_reduce':run(False),'with_unreduced':run(True)},sort_keys=True,indent=2)+"\n")

"""Compare conjunction membership and endpoints with independent exact algebra."""
from collections import Counter
from fractions import Fraction as Q
import json
from random import Random
import resource
from time import perf_counter
import sympy as s
from polynomial_region import Rule,Window,region,check
from rational_sign import OPS

x=s.symbols("x",real=True)


def coef(v):
    return tuple(Q(t) for t in reversed(s.Poly(v,x).all_coeffs()))


def main():
    out=Counter()
    begin=perf_counter()
    for seed in range(66890,67090):
        rng=Random(seed)
        ids=rng.sample(range(-9,11),5)
        sharp=seed%3!=0
        lo,hi=sorted(ids[3:])
        if seed%13==0:
            lo=hi
        w=Window(Q(lo),Q(hi),bool(seed%2),sharp)
        d=x-ids[0]
        p=(x-ids[1])**(1+seed%2)*(x**2-(2+seed%4))
        g=(x-ids[2])*(x-ids[1])
        raw=((p,d,list(OPS)[seed%6]),(g,1,list(OPS)[(seed+2)%6]))
        rules=tuple(Rule(coef(a),coef(b),c) for a,b,c in raw)
        z=region(rules,w)
        assert check(rules,w,z)
        if z.status=="empty_domain":
            assert lo==hi and not(w.left_closed and w.right_closed)
            out["empty_domain"]+=1
            continue
        polys=(p,d,g,x-lo,x-hi)
        master=s.Poly(s.prod(polys),x).sqf_part()
        true_roots=s.polys.polytools.real_roots(master)
        assert len(true_roots)==len(z.roots)
        def trial(y):
            if not (lo<y<hi or y==lo and w.left_closed and (lo!=hi or w.right_closed)
                    or y==hi and w.right_closed and (lo!=hi or w.left_closed)):
                return False
            for a,b,k in raw:
                aa,bb=s.sympify(a).subs(x,y),s.sympify(b).subs(x,y)
                if bb==0 or int(s.sign(aa)*s.sign(bb)) not in OPS[k]:
                    return False
            return True
        for root,b,k in zip(true_roots,z.roots,z.selected_roots):
            assert s.Rational(b.lo)<root<s.Rational(b.hi)
            assert k==trial(root)
        points=(z.roots[0].lo-1,*((a.hi+b.lo)/2 for a,b in zip(z.roots,z.roots[1:])),
                z.roots[-1].hi+1)
        assert tuple(trial(s.Rational(q)) for q in points)==z.intervals
        out.update(cases=1,checked_roots=len(z.roots),checked_cells=len(z.intervals),
                   accepted_roots=sum(z.selected_roots))
    return {"counts":out,"wall_s":perf_counter()-begin,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(main(),indent=2))

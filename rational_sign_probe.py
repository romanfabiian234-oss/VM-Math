"""Cross-check root counts, pole types, sampled signs and exact inequalities."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
from time import perf_counter
import json
import resource
import sympy as s
from rational_sign import inequality,verify_certificate,OPS


x=s.Symbol("x",real=True)


def coeff(p):
    return tuple(Q(y) for y in reversed(s.Poly(p,x).all_coeffs()))


def run():
    counts=Counter()
    times=Counter()
    for seed in range(54001,54181):
        r=Random(seed)
        a,b,c=r.sample(range(-9,10),3)
        h=s.Rational(r.randrange(1,15),r.randrange(1,7))
        p=(x-a)**(1+seed%3)*(x**2-h)*(x-b if seed%2 else 1)
        d=(x-a if seed%3 else 1)*(x-c)**(1+seed%2)
        if seed%11==0:
            p=s.S.Zero
        cmp=list(OPS)[seed%6]
        u,v=coeff(p),coeff(d)
        start=perf_counter()
        cert=inequality(u,v,cmp)
        assert verify_certificate(u,v,cmp,cert)
        times["certified_exact"]+=perf_counter()-start

        start=perf_counter()
        union=s.Poly(d*(p if p else 1),x).sqf_part()
        assert union.count_roots(-s.oo,s.oo)==len(cert.roots)
        for edge in cert.roots:
            lo,hi=s.Rational(edge.lo),s.Rational(edge.hi)
            assert union.count_roots(lo,hi)==1
            is_pole=bool(s.Poly(d,x).sqf_part().count_roots(lo,hi))
            assert is_pole==(edge.kind=="pole")
        if cert.roots:
            z=[cert.roots[0].lo-2]
            z.extend((a.hi+b.lo)/2 for a,b in zip(cert.roots,cert.roots[1:]))
            z.append(cert.roots[-1].hi+2)
        else:
            z=[Q(0)]
        for raw,bit in zip(z,cert.intervals,strict=True):
            point=s.Rational(raw)
            assert (int(s.sign(p.subs(x,point)/d.subs(x,point))) in OPS[cmp])==bit
        for edge,want in zip(cert.roots,cert.selected_roots,strict=True):
            assert want==(edge.kind!="pole" and 0 in OPS[cmp])
        times["sympy_independent"]+=perf_counter()-start
        counts.update(theories=1,roots=len(cert.roots),
                      poles=sum(t.kind=="pole" for t in cert.roots),
                      cells=len(cert.intervals),
                      selected_boundaries=sum(cert.selected_roots))
    return {"counts":counts,"times_s":times,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

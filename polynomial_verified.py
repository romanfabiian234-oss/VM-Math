"""Bounded polynomial equations with exact rational roots and a completeness certificate."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
import math
from pathlib import Path
import re
import resource
import time

from expression_eval import Unsupported, execute, parse
from linear_external import sample

DEGREE=5
COEFFICIENT_BITS=140
SEARCH_BOUND=2_000_000
ENVELOPES=tuple(re.compile(p) for p in (
    r"Solve (?P<eq>.+?) for (?P<var>[a-z])",
    r"Solve (?P<eq>.+)",
    r"(?:Let|Suppose) (?P<eq>.+?)\. (?:What is|Calculate) (?P<var>[a-z])",
    r"What is (?P<var>[a-z]) in (?P<eq>.+)",
    r"(?:Find|Determine) (?P<var>[a-z])(?: such that | so that |, given that )(?P<eq>.+)",
))

def envelope(q):
    if not isinstance(q,str) or len(q)>330:
        raise Unsupported("question_bound")
    if q.startswith("Factor "):
        raise Unsupported("factorization_request")
    if not q.endswith((".", "?")):
        raise Unsupported("terminator")
    for p in ENVELOPES:
        m=p.fullmatch(q[:-1])
        if m:
            eq=m["eq"]
            names=set(re.findall(r"[A-Za-z]",eq))
            var=m.groupdict().get("var")
            if len(names)==1 and (var is None or var in names) and eq.count("=")==1:
                l,r=eq.split("=")
                v=next(iter(names))
                return parse(l,variable=v),parse(r,variable=v)
    raise Unsupported("unsupported_envelope")


def narrow(p):
    while len(p)>1 and not p[-1]:
        p.pop()
    if len(p)>DEGREE+1 or any(max(x.numerator.bit_length(),x.denominator.bit_length())>COEFFICIENT_BITS for x in p):
        raise Unsupported("polynomial_bound")
    return p


def add(a,b,sign=1):
    p=[Q(0)]*max(len(a),len(b))
    for i,v in enumerate(a):p[i]+=v
    for i,v in enumerate(b):p[i]+=sign*v
    return narrow(p)


def mul(a,b):
    p=[Q(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):p[i+j]+=x*y
    return narrow(p)


def convert(code):
    stack=[]
    for kind,val in code:
        if kind=="number":
            p=[Q(val)]
        elif kind=="variable":
            p=[Q(0),Q(1)]
        elif kind=="unary":
            p=stack.pop()
            if val=="-":p=[-v for v in p]
        else:
            b,a=stack.pop(),stack.pop()
            if val in ("+","-"):p=add(a,b,1 if val=="+" else -1)
            elif val=="*":p=mul(a,b)
            elif val=="/" and len(b)==1 and b[0]:
                p=[x/b[0] for x in a]
            elif val=="**" and len(b)==1 and b[0].denominator==1 and 0<=b[0]<=DEGREE:
                p=[Q(1)]
                for _ in range(int(b[0])):p=mul(p,a)
            else:raise Unsupported("nonpolynomial")
        stack.append(narrow(p))
    return stack[0]


def horner(p,x):
    y=Q(0)
    for c in reversed(p):y=y*x+c
    return y


def divided(p,x):
    q=[Q(0)]*(len(p)-1)
    q[-1]=p[-1]
    for i in range(len(p)-3,-1,-1):
        q[i]=p[i+1]+x*q[i+1]
    if p[0]+x*q[0]:
        raise RuntimeError("division certificate")
    return narrow(q)


def divisors(n):
    if not 1<=n<=SEARCH_BOUND:
        raise Unsupported("factor_search_budget")
    s=set()
    for d in range(1,math.isqrt(n)+1):
        if n%d==0:s.update((d,n//d))
    return sorted(s)


def rational_roots(p):
    rest=p.copy()
    certificate=[]
    if len(rest)==1:
        raise Unsupported("not_nonconstant")
    while len(rest)>1:
        if len(rest)==2:
            root=-rest[0]/rest[1]
        elif not rest[0]:
            root=Q(0)
        else:
            den=math.lcm(*(q.denominator for q in rest))
            z=[int(q*den) for q in rest]
            common=math.gcd(*z)
            num,dom=divisors(abs(z[0]//common)),divisors(abs(z[-1]//common))
            if len(num)*len(dom)*2>20000:
                raise Unsupported("factor_search_budget")
            cand={Q(s*a,b) for a in num for b in dom for s in (-1,1)}
            root=next((x for x in sorted(cand) if horner(rest,x)==0),None)
            if root is None:
                raise Unsupported("not_split_over_rationals")
        rest=divided(rest,root)
        certificate.append(root)
    # Verify the product including multiplicities, not just successful substitutions.
    rebuilt=rest
    for x in certificate:rebuilt=mul(rebuilt,[-x,Q(1)])
    if rebuilt!=p or len(certificate)!=len(p)-1:
        raise RuntimeError("incomplete certificate")
    return sorted(set(certificate))


def symbolic_roots(p):
    import sympy as s
    if len(p)==1:
        raise Unsupported("not_nonconstant")
    x=s.Symbol("x")
    pol=s.Poly.from_list([s.Rational(q.numerator,q.denominator) for q in reversed(p)],x,domain=s.QQ)
    d=pol.ground_roots()
    if sum(d.values())!=pol.degree():
        raise Unsupported("not_split_over_rationals")
    return sorted(Q(int(q.p),int(q.q)) for q in d)


def run():
    start=time.process_time()
    details={}
    for module,seed,n in (("polynomial_roots",8481,200),("polynomial_roots_composed",9327,120)):
        rows,source=sample(seed,n,module)
        counters={"exact":Counter(total=len(rows)),"sympy":Counter(total=len(rows))}
        wall=Counter()
        for q,g in rows:
            for name,fn in (("exact",rational_roots),("sympy",symbolic_roots)):
                now=time.perf_counter()
                c=counters[name]
                try:
                    a,b=envelope(q)
                    p=add(convert(a),convert(b),-1)
                    output=fn(p)
                    if not output or any(execute(a,Q,substitute=x)!=execute(b,Q,substitute=x) for x in output):
                        raise RuntimeError("substitution certificate")
                    expected=sorted({Q(s.strip()) for s in g.split(",")})
                    c["right" if expected==output else "wrong"]+=1
                except (Unsupported,ValueError,ArithmeticError) as e:
                    c["refused"]+=1
                    c["reason_"+(str(e) if isinstance(e,Unsupported) else type(e).__name__)]+=1
                wall[name]+=time.perf_counter()-now
        details[module]={"source":source,"metrics":counters,"wall_s":wall}
    return {"modules":details,"cpu_s":time.process_time()-start,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(),indent=2,sort_keys=True)+"\n")

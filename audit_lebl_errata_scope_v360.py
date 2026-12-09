"""Verify the scope of independent mathematical changes, using author sources."""
import argparse,hashlib,json,re
from fractions import Fraction as Q
from html.parser import HTMLParser
from math import isqrt
from pathlib import Path
from subprocess import run

HASHES={
 "errata1.html":"76c6e96891b5878312017777342e85ef82fad1d9230de0662e8d88ec97d22957",
 "errata2.html":"1faa06e2850c1acf8fee02741daa4f216adb0e99856510d3ab34611243034123",
 "fta.html":"a7603aa4043caf966ad673978a790ac6f14068ea65c5ef390ddbcd51f44bbcf5",
 "monotone.html":"705f82abf33fd759bedb6eed7f2fe9b7f4b76a17187de429f1719453a5fc1545",
 "set.html":"7f3eda144f69f4827570fa2efaed0318a1889f05459787eaa2addc43974effa6",
 "swap.html":"17e5b014573467b21933347f16d4a086c93a63a12ccd27daf43c3c1173076e50",
 "old.pdf":"f9ac8072dbb2acfd9222ef3710b875781aa2b3c84dca794697254b8a6f1163b1",
}


class Plain(HTMLParser):
    def __init__(self):super().__init__();self.acc=[]
    def handle_data(self,s):self.acc.append(s)


def block(s,start,end):
    a=s.index(start)
    b=s.index(end,a+len(start))
    return s[a:b]


def r(n):
    d=2**n
    a=isqrt(2*d*d)
    assert a*a<2*d*d<(a+1)*(a+1)
    return Q(a,d)


def witness_checks():
    # Empty finite set admits no bijection with {1,...,n} for this
    # author's definition n>=1. Changing the convention changes the result.
    assert len(())==0 and len(range(1,1))==0 and len(range(1,2))==1
    f=lambda x:-1/Q(x)
    # Monotone since f(y)-f(x)=(y-x)/(xy)>0 for 0<x<y.
    # For every proposed F(0)=L, choose an integer k>|L|+1.
    # Then extension demands L<=f(1/k)=-k<L. These rationals check
    # the construction at representative L, not an empirical limit proof.
    for L in (Q(-100),Q(-1,11),Q(0),Q(17,13)):
        k=int(abs(L))+2
        assert f(Q(1,k))==-k<L and f(Q(1,k+1))<f(Q(1,k))
    # Constant 1: no strict modulus decrease, no modulus >=2, no zero.
    p=(Q(1),)
    assert len(p)-1==0 and sum(p)==1 and abs(p[0])<2
    # Rationals r_n are lower dyadic approximants to sqrt(2) with
    # error <2^-n. On X={0} U {1/k} into Q, let f_n(1/k)=r_min(n,k),
    # f(1/k)=r_k, and all functions 0 at 0.
    # Difference is zero for k<=n, and bounded by 2^-n for k>n
    # from the interval nesting. Each row in k is eventually r_n.
    # The a_n=r_n and f(1/k)=r_k sequences converge only in R, not Q.
    # Irrationality: a²=2b² for reduced a/b would force a,b even.
    for n in (1,2,8,15):
        for k in range(1,n+11):
            assert 0<=r(k)-r(min(n,k))<Q(1,2**n)
            if k>=n:assert r(min(n,k))==r(n)
    return [
       ("0.3.5","nonempty finite set","empty set with positive-integer codomain size"),
       ("3.6.10(a)","bounded increasing function","negative reciprocal on positive reals"),
       ("11.2.7","Cauchy-complete codomain","clipped rational dyadic approximants to square root of two"),
       ("11.5.1","nonconstant polynomial","constant one has no strict modulus decrease"),
       ("11.5.4","nonconstant polynomial","constant one fails growth with threshold two"),
       ("11.5.5","nonconstant polynomial","constant one never vanishes"),
    ]


def audit(folder):
    data={}
    for name,h in HASHES.items():
        raw=(folder/name).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==h
        if name.endswith(".html"):
            r=Plain()
            r.feed(raw.decode())
            data[name]=" ".join(" ".join(r.acc).split())
    e1=data["errata1.html"];e2=data["errata2.html"]
    assert all(k in e1 for k in ("Exercise 0.3.5","should be assumed nonempty","Exercise 3.6.10","should be bounded"))
    assert all(k in e2 for k in ("In Proposition 11.2.7","is complete is missing","Lemmas 11.5.1 and 11.5.4","polynomials are nonconstant is missing"))
    s=data["set.html"];m=data["monotone.html"];f=data["fta.html"]
    assert "The set of natural numbers" in s and r"\N \coloneqq \{ 1, 2, 3," in s and "nonempty and finite" in s
    assert "increasing and bounded" in m
    for marker in ("Lemma 11.5.1","Lemma 11.5.4","Theorem 11.5.5"):
        k=f.find(marker,f.index("As an application, we prove"))
        assert k>=0 and "nonconstant" in f[k:k+650]
    n=block(data["swap.html"],"Proposition 11.2.7 .","In other words")
    o=run(["pdftotext","-layout",str(folder/"old.pdf"),"-"],capture_output=True,text=True,check=True).stdout
    m=block(o,"Proposition 11.2.7.","In other words")
    assert "Cauchy-complete" in n and "Cauchy-complete" not in m and "uniformly" in n and "uniformly" in m
    assert "exists for all" in n and "exists for all" in m
    vals=witness_checks()
    return dict(author_scope_cases=len(vals),independent_problem_families=4,
                cases=[dict(id=i,premise=p,witness=w,excludes_counterexample=True) for i,p,w in vals],
                hashes=HASHES,fit_admitted=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")

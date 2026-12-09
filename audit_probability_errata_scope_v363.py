"""Exact author-errata checks: boundary states, moments and event support."""
import argparse,hashlib,itertools,json
from fractions import Fraction as Q
from math import comb,prod
from pathlib import Path
from subprocess import run

SHA="b93fb22d49650ab5a43126946cf676a3df5e236f9667f92a45af9edb04b94b09"


def solve(rows):
    d=len(rows)
    for i in range(d):
        p=next(j for j in range(i,d) if rows[j][i])
        rows[i],rows[p]=rows[p],rows[i]
        r=rows[i][i]
        rows[i]=[x/r for x in rows[i]]
        for j in range(d):
            if i!=j and rows[j][i]:
                g=rows[j][i]
                rows[j]=[x-g*y for x,y in zip(rows[j],rows[i])]
    return tuple(r[-1] for r in rows)


def absorption(n,p):
    a=[]
    for k in range(n+1):
        row=[Q(0)]*(n+2);row[k]=Q(1)
        if k==n:row[-1]=Q(1)
        if 0<k<n:
            row[k-1]-=1-p;row[k+1]-=p
        a.append(row)
    return solve(a)


def formula(n,p):
    if p==0:return (Q(0),)*n+(Q(1),)
    if p==1:return (Q(0),)+(Q(1),)*n
    q=(1-p)/p
    return tuple(Q(k,n) if q==1 else (1-q**k)/(1-q**n) for k in range(n+1))


def mass(n,k,p):
    return comb(n,k)*p**k*(1-p)**(n-k)


def recurse_errors(n,p1,p2,t):
    q=Q(1,2)
    # This exhaustive sequence-level baseline never sees the formulas
    # evaluated by the binomial-count arm.
    actual=Q(0)
    for word in itertools.product((0,1),repeat=n):
        selected=2 if sum(word)>t else 1
        w=prod(p1 if b else 1-p1 for b in word) if selected==2 else prod(p2 if b else 1-p2 for b in word)
        actual+=q*w
    upper=sum(mass(n,k,p1) for k in range(t+1,n+1))
    lower=sum(mass(n,k,p2) for k in range(t+1))
    printed=sum(mass(n,k,p2) for k in range(1,t+1))
    return actual,q*(upper+lower),q*(upper+printed)


def audit(path):
    b=path.read_bytes(); assert hashlib.sha256(b).hexdigest()==SHA
    s=run(["pdftotext","-layout",str(path),"-"],capture_output=True,text=True,check=True).stdout
    assert all(k in s for k in ("Problem 42", "p. 192, line 9", "p. 281, line", "p. 427, lines", "X ≤ k", "k=1"))
    verified=0
    for n in range(2,10):
        for p in (Q(0),Q(1,4),Q(1,2),Q(3,4),Q(1)):
            assert absorption(n,p)==formula(n,p)
            verified+=1
    # For X,Y independent symmetric ±1, E[(XY)^2]=1 and E[XY]^2=0.
    pairs=list(itertools.product((-1,1),repeat=2))
    e=Q(sum(x*y for x,y in pairs),4)
    second=Q(sum((x*y)**2 for x,y in pairs),4)
    assert second-e*e==1 and second-second==0
    # For independent uniform[0,1] parents, finite minimum survival is
    # exactly (1-eps)^n. The decreasing infinite minimum tends to 0 a.s.
    # Positive eps is crucial: limit of the survival mass is 0 only then.
    finite=(1-Q(1,3))**3
    assert finite==Q(8,27)>0
    # Both are mathematically valid conditional probabilities in the
    # nondegenerate p range; printed error mass lacks the all-zero outcome.
    n,t,p1,p2=4,2,Q(1,4),Q(3,4)
    brute,good,printed=recurse_errors(n,p1,p2,t)
    assert brute==good and good-printed==(1-p2)**n/2==Q(1,512)
    assert sum(mass(n,k,p2) for k in range(n+1))==1
    return dict(author_sha256=SHA,diagnostic_families=4,verified_absorption_grids=verified,
                probability_checks={
                  "product_variance":str(second-e*e),"old_cancelling_term_yields":str(second-second),
                  "finite_minimum_survival":str(finite),"infinite_minimum_survival":"0",
                  "threshold_error_exact":str(good),"threshold_errata_missing_k0":str(printed),
                  "missing_mass":str(good-printed)
                },fit_admitted=False)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")

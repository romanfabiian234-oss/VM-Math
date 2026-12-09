"""Exact rational enclosure of documented Rocq Interval mathematical examples."""
import argparse,json,math
from fractions import Fraction as Q
from pathlib import Path
from functools import lru_cache
from audit_flyspeck_atan_centered_v337 import raw_atan
from audit_flyspeck_elementary_box_v336 import mul, reciprocal

SOURCE="https://coqinterval.gitlabpages.inria.fr/#examples"
BITS=56
D=2**BITS

def down(x):return Q(x.numerator*D//x.denominator,D)
def up(x):return -down(-x)
def outward(x):return down(x[0]),up(x[1])
def root(x):
    if x<0:raise ValueError("nonnegative radicand required")
    q=math.isqrt((x.numerator<<(2*BITS))//x.denominator)
    l,r=Q(q,D),Q(q+1,D)
    assert l*l<=x<r*r
    return l,r
def pi_interval():
    a,b=raw_atan(Q(1,5));c,d=raw_atan(Q(1,239))
    # Machin identity, with the principal angles.
    return outward((16*a-4*d,16*b-4*c))
PI=pi_interval()

@lru_cache(maxsize=4096)
def angle(t):
    if not 1<=t<=2:raise ValueError("shifted atan domain")
    a,b=raw_atan((t-1)/(t+1))
    return outward((PI[0]/4+a,PI[1]/4+b))

def enclosure(n):
    lo=hi=Q(0)
    for i in range(n):
        x,y=Q(i,n),Q(i+1,n)
        u,v=root(x*x+2)[0],root(y*y+2)[1]
        numerator=angle(u)[0],angle(v)[1]
        denominator=u*(1+x*x),v*(1+y*y)
        a,b=outward(mul(numerator,reciprocal(denominator)))
        lo+=a/n;hi+=b/n
    return lo,hi
def rational(q):
    return str(q.numerator)+"/"+str(q.denominator)
def audit():
    assert PI[0]>Q(314159,100000) and PI[1]<Q(314160,100000)
    l,u=Q(5,96)*PI[0]**2,Q(5,96)*PI[1]**2
    tol=Q(1,1000)
    bounds=[]
    for n in (32,64,128,256,512,1024,2048):
        x,y=enclosure(n)
        assert x<=y
        ok=x>=u-tol and y<=l+tol
        bounds.append({"boxes":n,"width":rational(y-x),"proved":ok})
        if ok:
            # Recompute the complete disjoint partition and its outward bounds.
            assert enclosure(n)==(x,y)
            break
    # sin x=0 iff x=k*pi. Interval endpoints permit a finite integer test.
    low,high=Q(999),Q(1000)
    nr=range(low//PI[1]-1,high//PI[0]+2)
    k=[i for i in nr if i*PI[1]>=low and i*PI[0]<=high]
    assert all(i>0 for i in nr)
    assert k==[318]
    return dict(source=SOURCE,integral_exact_enclosure=bounds,integral_verified=bounds[-1]["proved"],
        root_candidate_count=len(k),root_exact_identification=True,independent_new_example_group=1,
        fit_admitted=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1
    a.out.write_text(json.dumps(audit(),indent=2,sort_keys=True)+"\n")

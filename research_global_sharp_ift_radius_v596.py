"""Sharp two-dimensional IFT radius under a global Euclidean Hessian bound."""
import argparse
from collections import Counter
from fractions import Fraction as F
from random import Random
from pathlib import Path
from experiment_queue import atomic

def penalty(x,d):
    return d*d/(x*x) if abs(d)<=x*x else 2*abs(d)-x*x
def gap(x,t,y):
    return x*x+y*y-1-penalty(x,y-2*t*x)
def maxgap(x,t):
    assert 0<x<1 and x*x+2*abs(t)*x<1
    k=2*t*x
    V={F(-1),F(1),k-x*x,k+x*x}
    y=k/(1-x*x)
    if abs(y-k)<=x*x:V.add(y)
    V={y for y in V if -1<=y<=1}
    return max(gap(x,t,y) for y in V)
def dot(x,y):return sum(u*v for u,v in zip(x,y))
def jets(f,g,d,h):
    delta=(h[0]-g[0],h[1]-g[1]);s=(h[0]+g[0],h[1]+g[1])
    return dot(delta,delta)+2*abs(2*f-dot(s,d))<=dot(d,d)

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    gen=Random(596);o=Counter()
    assert dot((F(9,10),F(9,10)),(F(9,10),F(9,10)))>1
    assert not jets(F(0),(F(0),F(1)),(F(9,10),F(9,10)),(F(0),F(0)))
    for i in range(2000):
        t=F(gen.randint(-110,110),gen.randint(1,20));lo=F(0);hi=F(1)
        for _ in range(18):
            x=(lo+hi)/2
            if x*x+2*abs(t)*x<1:lo=x
            else:hi=x
        assert maxgap(lo,t)<0
        # Verify the closed form for the optimum over candidate second gradients
        # against every independently randomized sample gradient.
        y=F(gen.randint(-1000,1000),1000);w=F(gen.randint(-1000,1000),300)
        q=y-2*t*lo
        assert w*w+2*abs(lo*w+q)>=penalty(lo,q)
        w0=-q/lo if abs(q)<=lo*lo else -lo*(1 if q>0 else -1)
        assert w0*w0+2*abs(lo*w0+q)==penalty(lo,q)
        assert gap(lo,t,y)<0
        # For normalized smooth quadratics with certified Hessian spectral norm
        # bound via row sums, every pair of actually attainable jets meets it.
        e,f,g=[F(gen.randint(-8,8),16) for _ in range(3)]
        z=lo;w=y
        Q=t*z+w+(e*z*z+2*f*z*w+g*w*w)/2
        assert jets(Q,(t,F(1)),(z,w),(t+e*z+f*w,1+f*z+g*w))
        o['strict_fold_obstruction_checks']+=1
    atomic(a.out,dict(route='sharp_global_hessian_ift_radius',checks=o,
       theorem='Assume F is C² on R², F(0,0)=0, |F_x(0,0)|=c, |F_y(0,0)|=b>0, and Euclidean operator norm ||D²F||≤a>0 globally. Then the maximal universally guaranteed symmetric open x-radius is (sqrt(c²+b²)-c)/a, with a unique C¹ root in the vertical strip |y|<b/a. A polynomial supplies the matching obstruction.',
       certificate='Normalize to Hessian norm 1, F_y(0)=1, F_x(0)=-t after reflection. Taylor supplies opposite signs at y=±1 for x²+2|t x|<1. Applying both directions of the convex smooth jet inequality to F+||·||²/2 gives ||g_d-g_0||²+2|2(F(d)-F(0))-(g_d+g_0)·d|≤||d||². At a zero with y-derivative 0 and x>0 let w=g_d,x+t and D=y-2tx. Minimize w²+2|xw+D|: D²/x² when |D|≤x², otherwise 2|D|-x². The middle candidate yields maximal gap x²-1+(2tx)²/(1-x²)<0, and both outer pieces are convex in y with strictly negative endpoint gaps because x²+2|tx|<1. Thus no zero can have a horizontal-gradient-only jet. At x=0 monotonicity in the open strip gives one simple root. Compactness and local persistence make the number of roots locally constant; opposite boundary signs exclude exits. For x beyond the radius the quadratic -c*x+b*y-a*(x²+y²)/2 fails to have any zero. The global domain is used by the convex smooth inequality, not silently relaxed.'))
if __name__=='__main__':main()

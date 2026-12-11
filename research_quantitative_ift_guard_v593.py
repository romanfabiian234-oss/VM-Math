"""Exact stronger sufficient radius and a sign-guard audit of an expert proof."""
from fractions import Fraction as F
from collections import Counter
from random import Random
from pathlib import Path
import argparse
from experiment_queue import atomic

def guard(a,b,c):
    assert a>0 and b>0 and c>=0
    r=b*b/(2*a*(c+b));h=b/a-r
    assert r*r+h*h<(b/a)**2
    margin=b*h-c*r-a*(r*r+h*h)/2
    assert margin>0
    return r,h,margin

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a0=p.parse_args()
    g=Random(593);o=Counter()
    for i in range(1000):
        a,b,c=F(g.randint(1,29),g.randint(1,19)),F(g.randint(1,29),g.randint(1,19)),F(g.randint(0,29),g.randint(1,19))
        r,h,margin=guard(a,b,c)
        source_r=b*b/(4*a*(c+2*b))
        assert r/source_r==2*(c+2*b)/(c+b)
        assert 2<r/source_r<=4
        # Source's printed upper bound on |F_y| cannot hold at the origin for R>0.
        assert b>b-a*r
        d,e,f=[a*F(g.randint(-8,8),16) for _ in range(3)]
        assert abs(d)+abs(e)<=a and abs(e)+abs(f)<=a
        c0=c*g.choice((-1,1))
        V=lambda x,y: c0*x+b*y+(d*x*x+2*e*x*y+f*y*y)/2
        for x in [-r,-r/2,F(0),r/2,r]:
            assert V(x,-h)<=-margin<0<margin<=V(x,h)
            for y in (-h, F(0),h):
                assert b+e*x+f*y>0
            o['exact_sign_brackets']+=1
        o['coefficient_profiles']+=1
    atomic(a0.out,dict(route='quantitative_ift_direction_and_margin',counts=o,
      proof='Require F(0,0)=0, |F_x(0,0)|=c, F_y(0,0)=b>0 and operator Hessian norm ≤a on the containing ball. On the rectangle |x|≤r, |y|≤h with r=b²/(2a(c+b)) and h=b/a-r, the corners satisfy r²+h²<(b/a)², so F_y≥b−a sqrt(r²+h²)>0. Taylor gives opposite signs at y=±h with margin bh−cr−a(r²+h²)/2=(b²/a)(s−s²)>0 for s=ar/b. The intermediate value theorem and local patches prove the graph, using a sufficient bound, not claiming it is optimal. The source printed an upper bound on |F_y| with a minus sign; at the origin alone it fails for any positive R. The intended lower bound on F_y follows from the gradient Lipschitz estimate.',
      source='University of Toronto MAT237Y1 §3.1, problem 7. Independent proof uses explicitly stated premises and the spectral Euclidean norm.'))
if __name__=='__main__':main()

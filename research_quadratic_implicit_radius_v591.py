"""A certified radius need not be sharp; open and closed targets differ."""
import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
from experiment_queue import atomic

def discriminant(a,b,c,x):return b*b-2*a*c*x
def exact_radius(a,b,c):return b*b/(2*abs(a*c))
def sufficient(a,b,c):return b*b/(4*abs(a)*(abs(c)+2*abs(b)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a0=p.parse_args()
    g=Random(591);C=Counter();rat=[]
    for i in range(1300):
        a,b,c=[F(g.choice((-1,1))*g.randint(1,29),g.randint(1,19)) for _ in range(3)]
        R=exact_radius(a,b,c);S=sufficient(a,b,c);s=1 if a*c>0 else -1
        assert R>S>0 and R/S==2+4*abs(b/c)
        assert discriminant(a,b,c,s*R)==0
        assert discriminant(a,b,c,s*R*F(103,100))<0
        assert discriminant(a,b,c,s*R*F(97,100))>0
        y=-b/a; x=s*R
        assert a*y*y/2+b*y+c*x==0 and a*y+b==0 and c!=0
        # Thus the fold value is a root, but the required derivative chain
        # equation c+(a y+b)*y'=0 has no finite solution there.
        for d in [F(1,2),F(1,3),F(7,9)]:
            w=-b/a+b*d/a;x=(-a*w*w/2-b*w)/c
            assert discriminant(a,b,c,x)==(b*d)**2 and a*w+b==b*d
            assert -c/(a*w+b)==-c/(b*d)
        rat.append(float(R/S));C['coefficient_roots']+=1
    atomic(a0.out,dict(route='sharp_open_implicit_radius',controls=C,
       sufficient_over_sharp_inverse=dict(min_ratio=min(rat),max_ratio=max(rat)),
       proof='For nonzero a,b,c the discriminant of a y²/2 + by + cx=0 is b²-2acx. The branch through zero exists smoothly on the largest symmetric open interval of radius b²/(2|ac|); a larger radius includes nonreal branches. At the limiting endpoint the function extends continuously but has no finite derivative since F_y=0 and F_x=c≠0. For a closed symmetric interval with C¹ demanded at the endpoints, the same radius is a supremum but not an admissible maximum. The quantitative sufficient radius b²/(4|a|(|c|+2|b|)) is smaller.',
       source='University of Toronto MAT237Y1 notes §3.1, problems 6–7.'))
if __name__=='__main__':main()

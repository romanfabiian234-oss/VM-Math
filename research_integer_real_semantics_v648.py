"""Same affine constraints; deliberately vary RT vs integer domain."""
import argparse
import collections
import math
import random
from fractions import Fraction
from pathlib import Path

from experiment_queue import atomic
from research_integer_recession_v644 import solve_open
from research_integer_recession_oracle_v645 import axis as integer_axis
from research_real_open_optimization_v647 import axis as real_axis,sup


def integer_program(rows,strict,obj,congs=()):
    def norm(row,is_strict):
        a,b,c=map(Fraction,row)
        m=math.lcm(a.denominator,b.denominator,c.denominator)
        return int(m*a),int(m*b),int(m*c)-int(is_strict)
    H=[norm(r,False) for r in rows]+[norm(r,True) for r in strict]
    A,B=map(Fraction,obj)
    d=math.lcm(A.denominator,B.denominator)
    result=solve_open(congs,H,(int(d*A),int(d*B)))
    if result[0]=="finite":
        return "max",Fraction(result[1],d),result[2],result[3]
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    rng=random.Random(164810)
    stats=collections.Counter()
    for _ in range(1550):
        p,q=rng.randint(-7,7),rng.randint(-7,7)
        source=[(1,p),(q,1+p*q)] # unimodular, real and integral correspond via inverse.
        coeff=[Fraction(rng.randint(-7,7),rng.randint(1,5)) for _ in range(2)]
        C=[]
        S=[]
        truthR=[]
        truthI=[]
        for (A,B),a in zip(source,coeff):
            lo=rng.choice([None,Fraction(rng.randint(-11,12),rng.randint(1,6))])
            hi=rng.choice([None,Fraction(rng.randint(-11,12),rng.randint(1,6))])
            cl,ch=rng.randrange(2),rng.randrange(2)
            if lo is not None: (C if cl else S).append((-A,-B,-lo))
            if hi is not None: (C if ch else S).append((A,B,hi))
            truthR.append(real_axis(lo,hi,cl,ch,a))
            lo=None if lo is None else math.ceil(lo) if cl else math.floor(lo)+1
            hi=None if hi is None else math.floor(hi) if ch else math.ceil(hi)-1
            truthI.append(integer_axis(lo,hi,0,1,a))
        obj=tuple(sum(a*row[i] for a,row in zip(coeff,source)) for i in (0,1))
        R=sup(C,S,obj)
        I=integer_program(C,S,obj)
        def check(ans,truth):
            ts=[a[0] for a in truth]
            tag=("infeasible" if "empty" in ts else
                 "unbounded" if "unbounded" in ts else
                 "sup_only" if "sup_only" in ts else "max")
            assert ans[0]==tag
            if tag in ("max","sup_only"):
                assert ans[1]==sum(a[1] for a in truth)
        check(R,truthR)
        check(I,truthI)
        stats[R[0]+"_real__"+I[0]+"_integer"]+=1
        if R[0] in ("max","sup_only") and I[0]=="max":
            assert R[1]>=I[1]
            stats["numeric_gap_despite_finite_both"]+=R[1]>I[1]
    # Strict bound has no real maximum, but integer x <= 2 always has one.
    assert sup([] ,[(1,0,3)],(1,0))[0:2]==("sup_only",3)
    assert integer_program([],[(1,0,3)],(1,0))[0:2]==("max",2)
    # Positive-width real region, no integer x: no witness even for unbounded y.
    assert sup([],[(1,0,1),(-1,0,0)],(0,1))[0]=="unbounded"
    assert integer_program([],[(1,0,1),(-1,0,0)],(0,1))==("infeasible",)
    atomic(args.out,dict(route="paired_real_integer_goal_domain_audit_not_language",
                         tests=1550,counters=dict(stats)))
if __name__=="__main__":
    main()

"""Lattice-aware row tightening that preserves the exact integer feasible set."""
import argparse
import collections
import itertools
import math
import random
from pathlib import Path

from experiment_queue import atomic
from research_congruence_exact_input_v639 import solve
from research_congruence_projection_v630 import intersect
from research_integer_relaxation_audit_v641 import lp


def tighten(rows,halfspaces):
    L=intersect(rows)
    if L is None:
        return None
    r,p,s,k,q=L
    out=[]
    for a,b,c in halfspaces:
        offset=a*r+b*s
        g=math.gcd(a*p+b*k,b*q)
        if g:
            out.append((a,b,offset+g*((c-offset)//g)))
        elif c<offset:
            return None
        else:
            out.append((a,b,c))
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    rng=random.Random(716428)
    stats=collections.Counter()
    for i in range(1450):
        box=(-6,8,-7,6)
        w=[(rng.randint(-8,9),rng.randint(-8,9),rng.randint(-12,13),rng.randint(1,18))
           for _ in range(rng.randrange(0,5))]
        hs=[(rng.randint(-9,9),rng.randint(-9,9),rng.randint(-19,19)) for _ in range(rng.randrange(1,6))]
        a,b=rng.choice([(1,0),(0,-1),(3,2),(11,-8),(3,-4)])
        cut=tighten(w,hs)
        def direct(h):
            if h is None:
                return []
            return [(x,y) for x,y in itertools.product(range(-6,9),range(-7,7))
                    if all((A*x+B*y-C)%M==0 for A,B,C,M in w)
                    and all(A*x+B*y<=C for A,B,C in h)]
        assert direct(hs)==direct(cut)
        if cut is None:
            stats["congruence_or_constant_infeasible"]+=1
            continue
        before=lp(box,hs,(a,b))
        after=lp(box,cut,(a,b))
        assert after is None or (before is not None and before[0]>=after[0])
        stats["tightened_a_row"]+=cut!=hs
        stats["improved_meaningfully"]+=before is not None and (after is None or before[0]>after[0])
        ints=direct(cut)
        if ints:
            val=max(a*x+b*y for x,y in ints)
            assert after is not None and val<=after[0]
            stats["cap_reaches_integer_optimum_after_only"]+=after[0]==val and before[0]!=val
    # y is an integer but 2y<=1; on the continuous relaxation y=1/2 and x may be huge.
    N=10**45+9
    box=(0,N,0,1)
    hs=[(0,2,1),(1,-2*N,0)]
    assert lp(box,hs,(1,0))[0]==N
    cut=tighten([],hs)
    assert lp(box,cut,(1,0))[0]==0
    assert solve([],box,[(*r,'<=') for r in cut],(1,0),'max')==(0,(0,0),1)
    # Shifted residue is necessary: x == -1 (mod 7), so x <= -2 means x <= -8, not -7.
    assert tighten([(1,0,-1,7)],[(1,0,-2)])==[(1,0,-8)]
    atomic(args.out,dict(route="lattice_row_cuts_exact_preservation_not_language",cases=1450,
        counters=dict(stats),large_lp_gap_closed_digits=len(str(N)),shifted_negative_bound_verified=True))
if __name__=="__main__":
    main()

"""Exact answer observables for ordered pairs, projections and unordered orbits."""
import argparse
import collections
import itertools
import random
from pathlib import Path

from experiment_queue import atomic
from research_congruence_projection_v630 import intersect
from research_congruence_exact_input_v639 import plan
from research_polygon_projection_v656 import project


def boxes_hs(box):
    lo,hi,l,h=box
    return [(1,0,hi),(-1,0,-lo),(0,1,h),(0,-1,-l)]


def count(rows,box,hs):
    (xl,xh,yl,yh),lo,hi=plan(box,[(*r,"<=") for r in hs])
    return project(intersect(rows),xl,xh,[(0,yl,1),*lo],[(0,yh,1),*hi])


def observables(rows,box,hs):
    p,x=count(rows,box,hs)
    X,Y,U,V=box
    swapped_rows=[(b,a,c,m) for a,b,c,m in rows]
    swapped_hs=[(b,a,c) for a,b,c in hs]
    q,y=count(swapped_rows,(U,V,X,Y),swapped_hs)
    assert p==q
    both=count([*rows,*swapped_rows],box,[*hs,*swapped_hs,*boxes_hs((U,V,X,Y))])[0]
    diag=count(rows,box,[*hs,(1,-1,0),(-1,1,0)])[0]
    assert p>=both>=diag and (both-diag)%2==0
    return {"pairs":p,"first_values":x,"second_values":y,"unordered_pairs":p-(both-diag)//2,
            "both_orientations":both,"diagonal":diag}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rng=random.Random(2018657)
    stats=collections.Counter()
    for i in range(2250):
        x0,x1=sorted(rng.sample(range(-10,11),2))
        y0,y1=sorted(rng.sample(range(-10,11),2)) if i%2 else (x0,x1)
        hs=[(rng.randint(-9,9),rng.randint(-9,9),rng.randint(-22,22))
              for _ in range(rng.randrange(5))]
        rows=[(rng.randint(-9,9),rng.randint(-9,9),rng.randint(-12,12),rng.randint(1,11))
                for _ in range(rng.randrange(4))]
        F={(x,y) for x,y in itertools.product(range(x0,x1+1),range(y0,y1+1))
             if all(a*x+b*y<=c for a,b,c in hs) and all((a*x+b*y-c)%m==0 for a,b,c,m in rows)}
        by=observables(rows,(x0,x1,y0,y1),hs)
        assert by==dict(pairs=len(F),first_values=len({x for x,y in F}),second_values=len({y for x,y in F}),
              unordered_pairs=len({tuple(sorted((x,y))) for x,y in F}),
              both_orientations=len({(x,y) for x,y in F if (y,x) in F}),diagonal=sum(x==y for x,y in F))
        stats["different_ordered_and_unordered"]+=by["pairs"]!=by["unordered_pairs"]
        stats["asymmetric_nonempty"]+=bool(F) and by["both_orientations"]!=by["pairs"]
        stats["distinct_first_vs_second"]+=by["first_values"]!=by["second_values"]
        stats["different_from_invalid_full_symmetry_formula"]+=by["unordered_pairs"]*2!=by["pairs"]+by["diagonal"]
        stats["all_four_counts_differ"]+=len({by[k] for k in ("pairs","first_values","second_values","unordered_pairs")})==4
    N=10**30
    result=observables([], (0,N,0,N),[(1,1,N)])
    assert result["pairs"]==(N+1)*(N+2)//2
    assert result["unordered_pairs"]==(result["pairs"]+N//2+1)//2
    assert result["first_values"]==result["second_values"]==N+1
    assert observables([], (0,5,0,5),[(1,-1,-1)])["unordered_pairs"]==15
    atomic(a.out,dict(route="ordered_projection_unordered_answer_contracts_exact",
         independent_checks=2250,wide_triangle_closed_form=True,counts=dict(stats)))
if __name__=="__main__":
    main()

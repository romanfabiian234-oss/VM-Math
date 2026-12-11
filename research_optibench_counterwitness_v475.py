"""Compute certified contradictions or incomplete labels from pre-selected roots.
No source code or raw passages are executed or redistributed.
"""
import argparse
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from experiment_queue import atomic

def gas(oil):
    """max revenue with exact grade ratios and total stock via 2D intersections."""
    water=1000; alpha=500+oil
    if oil<=500:
        y=F(0);x=2*alpha
    elif oil<=1000:
        y=10*(F(alpha)-F(alpha+water,2));x=alpha+water-y
    else:
        x=0;y=alpha+water
    assert x>=0 and y>=0 and F(x,2)+F(3*y,5)<=alpha and x+y<=alpha+water
    sale=12*x+14*y
    cap= min(24*alpha,2*(alpha+water)+20*alpha,14*(alpha+water))
    assert sale==cap # each bound independently follows from units or minimum blend.
    spend=25*min(oil,500)+20*min(max(oil-500,0),500)+15*max(oil-1000,0)
    return sale-spend,(x,y)

def auto_all():
    """Enumerate x/y for both activation choices and derive maximal feasible z."""
    goods=((3,60,2),(6,80,3),(10,50,4)) # steel half-tons, 2× labor; objective k$
    best={};opts={}
    for flag in product((0,1),repeat=3):
        r,s,t=flag
        for x in range(1000,4001) if r else [0]:
            sy=min((20000-3*x)//6,(240000-60*x)//80)
            for y in range(1000,sy+1) if s else [0]:
                z=min((20000-3*x-6*y)//10,(240000-60*x-80*y)//50) if t else 0
                if t and z<1000:continue
                score=2*x+3*y+4*z
                if score>best.get(flag,-1):best[flag]=score;opts[flag]=(x,y,z)
    flag=max(best,key=best.__getitem__)
    return (best[flag],opts[flag]),{''.join(map(str,f)):dict(score_k=best[f],point=opts[f]) for f in best}

def test_stocks():
    # Boxes by product type: two sweatshirt variants, then two shirt variants.
    author=(175,58,500,0); box_units=(3,3,1,1); minutes_per_box=(10,25,8,21)
    uses=[sum(x*y for x,y in zip(author,r)) for r in [box_units,minutes_per_box,(36,48,25,35)]]
    assert uses==[1199,7200,21584] and sum(author)==733
    # Independent feasible witness under pooled-stock, not a claimed optimum.
    z=(188,205,19,2)
    assert sum(z)<=500 and all(sum(x*y for x,y in zip(z,row))<=cap for row,cap in
        [(box_units,1200),(minutes_per_box,7200),((36,48,25,35),25000)])
    return uses,sum(author),(sum(v*w for v,w in zip(z,(90,125,45,65))),z)

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True);cli.add_argument('--threads',type=int,required=True);args=cli.parse_args()
    # All feasible y breakpoints/all pricing breakpoints are 0,500,1000,1500.
    # Profit is linear between successive breakpoints and hence endpoints suffice.
    pieces={p:gas(p) for p in (0,500,1000,1500)}
    assert pieces=={0:(12000,(1000,0)),500:(11500,(2000,0)),1000:(12500,(0,2500)),1500:(12000,(0,3000))}
    for p in range(1501):
        assert gas(p)[0]<=12500
    (best,point), modes=auto_all()
    assert modes['111']['score_k']==9666 and best>=10332 and best>modes['111']['score_k']
    # Independent valid upper bound for *all* integer allocations including any unused type:
    # weighted sum of steel and labor gives an upper limit on each objective coefficient.
    steel,labor=F(14,45),F(4,225)
    assert all(steel*a+labor*b>=p for a,b,p in [(3,60,2),(6,80,3),(10,50,4)])
    dualbound=steel*20000+labor*240000
    x,y,z=point
    assert best==dualbound//1==10488 and 3*x+6*y+10*z<=20000 and 60*x+80*y+50*z<=240000 and point==(3110,0,1067)
    uses,count,pooled=test_stocks()
    # Three-shift answer cannot serve interval uniquely covered by shift four.
    assert 46*135+23*140+38*190==16650 and 30*188+16650==22290
    atomic(args.out,dict(route='ground_key_cross_check',case_140_ordered_price_tier_profit={p:int(z) for p,(z,w) in pieces.items()},
      case_140_optimal_purchased_gallons=1000,case_140_optimal_output=[int(v) for v in pieces[1000][1]],
      case_278_optional_max=[best,point],case_278_independent_fractional_upper_k=str(dualbound),case_278_by_activation=modes,
      case_213_reference_boxes=count,case_213_resource_use=uses,case_213_pooled_witness_not_optimality=pooled,
      case_579_distinct_shift4_requirement_and_full_cost=[30,22290]))
if __name__=='__main__':main()

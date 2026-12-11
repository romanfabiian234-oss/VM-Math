"""Checked projection, feasibility, and exact-vs-strict natural tasks."""
import argparse,collections,operator,random
from fractions import Fraction as F
from pathlib import Path
from integer_box_projection_v461 import project
from experiment_queue import atomic
OPS={'=':operator.eq,'<':operator.lt,'>':operator.gt,'<=':operator.le,'>=':operator.ge}
def holds(i,j,facts):return all(OPS[op](a*i+b*j,c) for a,b,op,c in facts)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    # Two author roots with a shared landscaping storyline, therefore one source family.
    grass=project(((0,1500),(0,250)),[(2,12,'=',3000)],(1,1,0))
    assert grass['count']==251 and grass['bounds']==(250,1500)
    f=[(3,15,'<=',3000)]
    assert holds(200,100,f) and not holds(600,200,f) and holds(500,100,f)
    # Independent Diophantine modular check: bracelets = (100 - 9 * necklaces)/5.
    gems=project(((0,12),(0,20)),[(9,5,'=',100)],(1,1,0))
    assert gems['count']==3 and [(x,(100-9*x)//5) for x in range(12) if (100-9*x)%5==0]==[(0,20),(5,11),(10,2)]
    assert holds(3,F('18.6'),[(9,5,'>',100)]) # Algebraic graph, but fractional sales not permitted.
    # Source fundraiser: counts are variables. Supplemental cap is explicitly authored here.
    charity=[(25,-1250,'>=',20000)]
    pairs=[((1300,10),(1300,5)),((1600,16),(1200,9)),((2000,4),(2500,10))]
    receipts=[tuple(25*t-1250*c for t,c in p) for p in pairs]
    assert receipts==[(20000,26250),(20000,18750),(45000,50000)]
    constrained=project(((0,1600),(1,8)),charity+[(1,-200,'<=',0)],(0,1,0))
    assert constrained['bounds']==(6,8) and constrained['count']==753
    rng=random.Random(4611);C=collections.Counter()
    for _ in range(550):
        l,h=sorted(rng.sample(range(-14,15),2)); bot,top=sorted(rng.sample(range(-12,12),2))
        box=((l,h),(bot,top))
        E=[(F(rng.randrange(-8,9),rng.randrange(1,5)),F(rng.randrange(-8,9),rng.randrange(1,5)),rng.choice(list(OPS)),F(rng.randrange(-28,29),rng.randrange(1,5))) for _ in range(rng.randrange(6))]
        g,h2,k=(F(rng.randrange(-9,10),rng.randrange(1,4)) for j in range(3))
        pairs=[(g*i+h2*j+k,(i,j)) for i in range(l,h+1) for j in range(bot,top+1) if holds(i,j,E)]
        z=project(box,E,(g,h2,k))
        assert len(pairs)==z['count']
        if not pairs:assert z['state']=='inconsistent'
        else:
            lo=min(x for x,_ in pairs);hi=max(x for x,_ in pairs)
            assert z['bounds']==(lo,hi) and z['state']==('certified' if lo==hi else 'underdetermined')
            assert (lo,z['witnesses'][0]) in pairs and (hi,z['witnesses'][1]) in pairs
        C[z['state']]+=1
    atomic(a.out,dict(route='finite_integer_constraint_projection',controls=dict(C),
        checks=dict(landscaping_budget_equal_count=grass['count'],exact_jewelry_combinations=gems['count'],
             fractional_graph_point_distinction=True,charity_receipts=receipts,authored_capacity_pairs=constrained['count']),
        source='https://im.kendallhunt.com/HS/students/1/2/22/index.html',
        limitation='Explicit finite integer box, author constraints manually encoded; supplemental capacity and box introduced openly, not blanket natural language or LP solver.'))
if __name__=='__main__':main()

"""Explicit domains and proof of objective equivalence under distinct scope."""
import argparse
from fractions import Fraction as F
from pathlib import Path
from random import Random
from experiment_queue import atomic

def reduce(n,t,a,b,p,q):
    values=[]
    for x in range(n+1):
        if a*x>t:break
        top=min(n-x,(t-a*x)//b)
        ys=range(top+1) if q==0 else [top if q>0 else 0]
        values.extend((p*x+q*y,x,y) for y in ys)
    score=max(v[0] for v in values)
    return score,sorted((x,y) for v,x,y in values if v==score)

def enumerate_all(n,t,a,b,p,q):
    scores={(x,y):p*x+q*y for x in range(n+1) for y in range(n+1-x) if a*x+b*y<=t}
    score=max(scores.values())
    return score,sorted(xy for xy,v in scores.items() if v==score),len(scores)

def dual(n,t,a,b,p,q):
    vals=[(F(0),F(max(0,p,q))),
         (max(F(0),F(p,a),F(q,b)),F(0))]
    if a!=b:
        m=F(p-q,a-b);j=p-a*m
        if m>=0 and j>=0:vals.append((m,j))
    m,j=min(vals,key=lambda x:t*x[0]+n*x[1])
    assert m>=0 and j>=0 and m*a+j>=p and m*b+j>=q
    return t*m+n*j,m,j

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);cli=p.parse_args()
    source=(10,24,2,3,8,10)
    score,solutions,count=enumerate_all(*source)
    assert reduce(*source)==(88,[(6,4)]) and (score,solutions)==(88,[(6,4)])
    ub,m,j=dual(*source)
    assert (ub,m,j)==(88,2,4) # score = 2*hours + 4*units exactly
    t_candidates=[]
    for t in range(16,32):
        value,opt,_=enumerate_all(10,t,2,3,8,10)
        eq=[(8*x+10*y,x,y) for x in range(11) for y in range(11-x) if 2*x+3*y==t and x+y==10]
        if not eq or max(eq)[0]!=value:t_candidates.append((abs(t-24),t,value,opt,bool(eq)))
    assert t_candidates
    closest=min(t_candidates);assert closest==(5,19,74,[(8,1)],False)
    rng=Random(467);total=0;dual_gap=0;varied=0
    for _ in range(2300):
        n=rng.randrange(0,35);t=rng.randrange(0,160)
        a,b=rng.choices(range(1,14),k=2);p,q=rng.choices(range(-5,31),k=2)
        score,opt,count0=enumerate_all(n,t,a,b,p,q)
        bound,_,_=dual(n,t,a,b,p,q)
        assert (score,opt)==reduce(n,t,a,b,p,q) and score<=bound
        total+=count0;dual_gap+=int(score<bound);varied+=int(len(opt)>1)
    atomic(cli.out,dict(route='objective_and_nearby_scope',root='MAP_9205',source=(88,[[6,4]]),initial_feasible_count=count,
       exact_dual=[2,4],nearest_changed_time_cap_differs_from_equalities=closest,
       control_groups=2300,control_feasible_points=total,integer_relaxation_gap_families=dual_gap,multioptimum_groups=varied))
if __name__=='__main__':main()

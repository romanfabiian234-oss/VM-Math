"""Activation constraints and mutually exclusive vs shared production capacity."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random
from experiment_queue import atomic

def clothing(hours,cloth,h,w,m,f):
    best=(-1,None); naive=(-1,None); by_activated={}
    for x in range(1+min(hours//h[0],cloth//w[0])):
        stop=min((hours-h[0]*x)//h[1],(cloth-w[0]*x)//w[1])
        for y in range(1+stop):
            zmax=min((hours-h[0]*x-h[1]*y)//h[2],(cloth-w[0]*x-w[1]*y)//w[2])
            for z in sorted({0,zmax}):
                p=(x,y,z);r=sum(c*v for c,v in zip(m,p))
                state=tuple(v>0 for v in p)
                z1=r-sum(d*q for d,q in zip(f,state))
                best=max(best,(z1,p));naive=max(naive,(r,p))
                by_activated[state]=max(by_activated.get(state,(-10**9,None)),(z1,p))
    return best,naive,by_activated

def staff(a,b,requirements,cap):
    # For each commodity, precompute feasible per-line assignment options; convolve
    # resource use across commodities. Retains exact overall worker counts for setup fees.
    states={(0,0):[]}
    for r,s,l in zip(a,b,requirements):
        cand=[(i,j) for i,j in product(range(cap[0]+1),range(cap[1]+1)) if r*i+s*j>=l]
        nxt={}
        for (p,q),choices in states.items():
            for i,j in cand:
                if p+i<=cap[0] and q+j<=cap[1]:nxt[(p+i,q+j)]=choices+[(i,j)]
        states=nxt
    return states

def independent_staff(a,b,requirements,cap):
    optionlists=[]
    for r,s,l in zip(a,b,requirements):
        optionlists.append([(i,j) for i,j in product(range(cap[0]+1),range(cap[1]+1)) if r*i+s*j>=l])
    return {tuple(map(sum,zip(*pts))) for pts in product(*optionlists)
           if all(u<=v for u,v in zip(map(sum,zip(*pts)),cap))}

def cost(uses,w,f):return sum(v*d for v,d in zip(uses,w))+sum(d for v,d in zip(uses,f) if v>0)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    h,w=(3,2,6),(4,3,4);m,fee=(6,4,7),(200,150,100)
    b0,n0,by=clothing(150,160,h,w,m,fee)
    exact={(x,y,z):sum(v*q for v,q in zip((x,y,z),m))-sum(q for v,q in zip((x,y,z),fee) if v)
           for x,y,z in product(range(54),repeat=3)
           if 3*x+2*y+6*z<=150 and 4*x+3*y+4*z<=160}
    assert b0[0]==max(exact.values()) and b0[0]!=n0[0]
    qty1,qty2,minimum=(20,30,40),(50,35,45),(120,150,200)
    cap=(7,7); wages=(500,900);fixed=(1000,2000)
    st=staff(qty1,qty2,minimum,cap)
    assert set(st)==independent_staff(qty1,qty2,minimum,cap)
    z,plan=min((cost(v,wages,fixed),v) for v in st)
    # Alternative interpretation: the one worker jointly contributes all outputs.
    copro=min((cost((i,j),wages,fixed),(i,j)) for i,j in product(range(8),repeat=2) if all(
       a1*i+a2*j>=k for a1,a2,k in zip(qty1,qty2,minimum)))
    assert copro[0]<z and z==cost(tuple(map(sum,zip(*st[plan]))),wages,fixed)
    rng=Random(488);controls=0;feasible=0
    for _ in range(620):
        p0=tuple(rng.randrange(1,6) for _ in range(3))
        p1=tuple(rng.randrange(1,6) for _ in range(3))
        d=tuple(rng.randrange(2,13) for _ in range(3));ca=(rng.randrange(1,5),rng.randrange(1,5))
        z1=staff(p0,p1,d,ca)
        z2=independent_staff(p0,p1,d,ca)
        assert set(z1)==z2
        feasible+=bool(z1);controls+=1
    atomic(a.out,dict(route='typed_activation_and_coproduct',clothing_indivisible_optimum=b0,clothing_objective_without_setups=n0,
        clothing_independent_feasible_points=len(exact),glue_separate_assignments={'cost':z,'line_totals':plan,'assignment':st[plan]},
        glue_coproduct_alternative={'cost':copro[0],'line_totals':copro[1]},random_comparison_families=controls,
        random_feasible=feasible,caveat='Two explicitly different formal interpretations of worker production; not a claim both are official. No benchmark text or numeric key read.'))
if __name__=='__main__':main()

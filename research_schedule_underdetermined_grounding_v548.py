"""Even an oracle beam and exact feasibility may leave endpoint choice ambiguous."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random
from experiment_queue import atomic
from research_typed_temporal_bounds_v545 import D0,R0,L0,U0,closure,reduced,validate
from research_temporal_contradiction_core_v547 import core,tagged

def opt(d,r,L,U,H,n):
    z=closure(n+1,reduced(d,r,L,U,H))
    if z is None:return None
    s=z[n][:n];k=max(x+t for x,t in zip(s,d))
    assert validate(d,r,L,U,k,s)
    return k

def contrast(Q,flip):
    u,v,t,g=Q
    r=1 if flip else 0
    y=list(t);y[r]='SF'[y[r]=='S']
    A=(u,v,''.join(y),g)
    return (Q,A)

def panel(d,rows,L,U,H,amb):
    amb=set(amb);N=len(d)
    B=[contrast(x,i%2) if i in amb else (x,) for i,x in enumerate(rows)]
    ref=opt(d,rows,L,U,H,N)
    assert ref is not None
    naive=Counter();seen=set()
    for z in product(*B):
        k=opt(d,z,L,U,H,N)
        if k is None:continue
        naive['complete_feasible']+=1;seen.add(k)
        naive['candidates_with_correct_opt']+=k==ref
    c=Counter()
    fix=[x[0] for x in B if len(x)==1];A=[x for x in B if len(x)==2]
    def go(i,path):
        P=fix+path
        z=closure(N+1,reduced(d,P,L,U,H))
        if z is None:
            receipt=core(N+1,tagged(d,P,L,U,H))
            assert receipt is not None
            c['covered_infeasible_leaves']+=1<<(len(A)-i)
            c['proof_prunes']+=1
            return
        if i==len(A):
            c['complete_feasible']+=1;return
        for P in A[i]:go(i+1,path+[P])
    go(0,[])
    assert c['complete_feasible']==naive['complete_feasible']
    assert c['complete_feasible']+c['covered_infeasible_leaves']==1<<len(A)
    return dict(feasible_programs=c['complete_feasible'],min_opt=min(seen),max_opt=max(seen),
                distinct_optima=len(seen),correct_opt_branches=naive['candidates_with_correct_opt'],
                pruned=c['covered_infeasible_leaves'],proof_prunes=c['proof_prunes'],reference=ref)

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    C=panel(D0,R0,L0,U0,16,[3,4,6,7,9,12,13])
    S=Counter();g=Random(548)
    for j in range(200):
        n=5;d=[g.randint(1,10) for _ in range(n)]
        real=[g.randint(0,13) for _ in d]
        R=[]
        for i,k in [(0,1),(0,2),(1,3),(2,3),(3,4),(2,4)]:
            t=g.choice(('SS','FS','FF','SF'))
            w=real[k]+(d[k] if t[1]=='F' else 0)-real[i]-(d[i] if t[0]=='F' else 0)-g.randint(0,3)
            R.append((i,k,t,w))
        H=max(s+x for s,x in zip(real,d));L={i:real[i]-g.randint(0,3) for i in (0,3)}
        L={i:max(0,x) for i,x in L.items()}
        U={i:real[i]+d[i]+g.randint(0,3) for i in (1,4)}
        s=panel(d,R,L,U,H,range(6))
        S['roots']+=1;S['unique_program']+=s['feasible_programs']==1
        S['invariant_optimum']+=s['distinct_optima']==1
        S['ambiguous_program_but_identified_optimum']+=s['feasible_programs']>1 and s['distinct_optima']==1
        S['candidates_total']+=64;S['covered_infeasible']+=s['pruned']
        S['proof_prunes']+=s['proof_prunes']
    atomic(a.out,dict(route='typed_endpoint_ambiguity_projection',cmu=C,controls=S,
      contract='Optimistic candidate set deliberately includes exact target. The supplied horizon is a premise, not a fitted hidden answer; CMU uses documented 16-day windows and deadline to evaluate consistency. Chosen source endpoints are masked with the opposite anchor, no language examples loaded or fit. Only under promise of a consistent project can contradiction reject an interpretation. Neither a contradiction nor a numeric match by itself provides evidence of real-text correctness.'))
if __name__=='__main__':main()

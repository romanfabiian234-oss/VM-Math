"""Exact robust lower/upper earliest-completion objectives for same-direction choices."""
import argparse,itertools
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter
from experiment_queue import atomic
from research_typed_temporal_bounds_v545 import D0,R0,L0,U0,closure,fweight
from research_schedule_underdetermined_grounding_v548 import contrast,panel

def model(d,rows,L,U,H,amb):
    n=len(d);base=[];pairs=[]
    for i,r in enumerate(rows):
        a=fweight(d,r)
        if i not in amb:base.append(a)
        else:
            b=fweight(d,contrast(r,i%2)[1]);assert a[:2]==b[:2]
            pairs.append(tuple(sorted((a,b),key=lambda z:z[2])))
    # Wider differences first as a fixed branching order, no source tie labels.
    pairs.sort(key=lambda z:z[0][2]-z[1][2])
    releases=[(n,i,L.get(i,0)) for i in range(n)]
    caps=[(i,n,t-min(U.get(i,H),H)) for i,t in enumerate(d)]
    C=Counter()
    def exact(chosen,use_caps):
        C['closures']+=1
        A=closure(n+1,base+releases+(caps if use_caps else [])+list(chosen))
        if A is None:return None
        s=A[n]
        return max(s[i]+d[i] for i in range(n))
    strongest=[z[1] for z in pairs];weakest=[z[0] for z in pairs]
    minimum=exact(weakest,True)
    if minimum is None:return None,C
    best=minimum
    def visit(k,current,weak):
        nonlocal best
        # weakest completion is optimal among all weaker paths in this subtree.
        if weak is None:
            C['infeasible_subtrees']+=1;return
        best=max(best,weak)
        if k==len(pairs):return
        full=exact(current+strongest[k:],True)
        if full is not None:
            assert full>=weak
            best=max(best,full);C['strong_feasible_subtrees']+=1;return
        u=exact(current+strongest[k:],False)
        bound=H if u is None else min(u,H)
        if bound<=best:
            C['upper_bound_subtrees']+=1;return
        # Strong branch first. Weak branch retains the already known feasible value.
        w=exact(current+[strongest[k]]+weakest[k+1:],True)
        visit(k+1,current+[strongest[k]],w)
        visit(k+1,current+[weakest[k]],weak)
    visit(0,[],minimum)
    return (minimum,best),C

def direct(d,rows,L,U,H,amb):
    n=len(d)
    options=[contrast(r,k%2) if k in amb else (r,) for k,r in enumerate(rows)]
    base=[(n,i,L.get(i,0)) for i in range(n)]+[(i,n,t-min(U.get(i,H),H)) for i,t in enumerate(d)]
    v=[]
    for tup in itertools.product(*options):
        A=closure(n+1,base+[fweight(d,r) for r in tup])
        if A is not None:v.append(max(A[n][i]+d[i] for i in range(n)))
    return (min(v),max(v)) if v else None

def checked(d,R,L,U,H,amb):
    x,s=model(d,R,L,U,H,amb);y=direct(d,R,L,U,H,amb)
    assert x==y
    return x,s

def main():
    a=argparse.ArgumentParser();a.add_argument('--threads',type=int,required=True);a.add_argument('--out',type=Path,required=True);z=a.parse_args()
    cmu,s=checked(D0,R0,L0,U0,16,{3,4,6,7,9,12,13})
    rand=Random(549);C=Counter();lo=Counter()
    for j in range(120):
        n=7;D=[rand.randint(1,10) for _ in range(n)]
        witness=[rand.randint(0,15) for _ in D]
        ids=list(range(n));rand.shuffle(ids)
        R=[];c=[(i,k) for i,k in itertools.combinations(ids,2)];rand.shuffle(c)
        for i,k in c[:(8 if j<100 else 11)]:
            typ=rand.choice(('SS','SF','FS','FF'))
            delta=witness[k]+(D[k] if typ[1]=='F' else 0)-witness[i]-(D[i] if typ[0]=='F' else 0)
            R.append((i,k,typ,delta-rand.randint(0,4)))
        L={i:max(0,witness[i]-rand.randint(0,4)) for i in range(n) if i%2==0}
        U={i:witness[i]+D[i]+rand.randint(0,3) for i in range(n) if i%2==1}
        H=max(i+j for i,j in zip(witness,D))
        if j%11==0:H-=3
        x,q=checked(D,R,L,U,H,set(range(len(R))))
        C.update(q);C['explicit_assignments']+=1<<len(R);C['roots']+=1
        C['infeasible_roots']+=x is None;C['different_extrema']+=bool(x and x[0]!=x[1])
        lo['max_closures']=max(q['closures'],lo['max_closures'])
    atomic(z.out,dict(route='monotone_endpoint_ambiguity_exact_range',cmu={'range':cmu,'closures':s['closures'],'explicit_assignments':128},controls=dict(C|lo),
     assumptions='Every alternative in a clause reduces to the same ordered start-variable pair and differs only by a scalar lower bound. Fixed durations and same release/deadline facts across alternatives. Strong/weak pruning is invalid for swapped directions or arbitrary clause changes. The interval gives extrema, not attainment of every intermediate value.'))
if __name__=='__main__':main()

"""Proven answer bounds when branches can reverse directions or add different edges."""
import argparse
from collections import Counter
from itertools import product
from random import Random
from pathlib import Path
from experiment_queue import atomic
from research_typed_temporal_bounds_v545 import closure

def reduce_set(edges):
    q={}
    for a,b,w in edges:q[a,b]=max(q.get((a,b),w),w)
    return q
def lists(q):return [(a,b,w) for (a,b),w in sorted(q.items())]
def common(groups):
    ds=[reduce_set(x) for x in groups]
    return lists({k:min(d[k] for d in ds) for k in set.intersection(*(set(d) for d in ds))})
def strongest_union(groups):
    return lists(reduce_set(z for a in groups for z in a))

def exact(d,F,opts,H):
    n=len(d);cap=[(k,n,t-H) for k,t in enumerate(d)]
    b=None
    for z in product(*opts):
        A=closure(n+1,F+cap+[e for edges in z for e in edges])
        if A is None:continue
        o=max(A[n][i]+d[i] for i in range(n))
        b=(o,o) if b is None else (min(b[0],o),max(b[1],o))
    return b
def pruned(d,F,op,H):
    C=Counter();n=len(d)
    cap=[(k,n,t-H) for k,t in enumerate(d)]
    op=sorted(op,key=lambda x:(-len(x),-len(common(x))))
    weak=[common(s) for s in op]
    strong=[strongest_union(s) for s in op]
    def value(edges,cap=True):
        C['closures']+=1
        a=closure(n+1,F+(caplist if cap else [])+edges)
        if a is None:return None
        assert all(a[n][i] is not None for i in range(n))
        return max(a[n][i]+d[i] for i in range(n))
    caplist=cap
    b=None;cnt=len(op); witnesses={}
    def explore(j,edges,indices):
        nonlocal b
        lower=value(edges+[e for r in weak[j:] for e in r])
        if lower is None:
            C['infeasible_branch_blocks']+=1;return
        if j==cnt:
            C['full_assignments_solved']+=1
            if b is None:b=(lower,lower);witnesses['min']=witnesses['max']=indices
            if b[0]>lower:b=(lower,b[1]);witnesses['min']=indices
            if b[1]<lower:b=(b[0],lower);witnesses['max']=indices
            return
        if b and lower>=b[0]:
            upper=value(edges+[e for r in strong[j:] for e in r],False)
            if min(H,upper if upper is not None else H)<=b[1]:
                C['interval_covered_blocks']+=1;return
        for i,selected in enumerate(op[j]):
            explore(j+1,edges+list(selected),indices+(i,))
    explore(0,[],tuple())
    if b:
        for sign,target in zip(('min','max'),b):
            edges=[e for k,i in enumerate(witnesses[sign]) for e in op[k][i]]
            # Same target also checked with unpruned solver restricted to witness.
            assert exact(d,F,[(edges,)],H)==(target,target)
    return b,C

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    D=[1,1,1];F=[(3,i,0) for i in range(3)]
    op=[([(0,1,4)],[(1,2,4)])]
    assert exact(D,F,op,12)==(5,5)
    assert exact(D,F,[(strongest_union(op[0]),)],12)==(9,9)
    assert pruned(D,F,op,12)[0]==(5,5)
    G=Random(550);C=Counter()
    for j in range(180):
        n=5;d=[G.randint(1,9) for _ in range(n)];H=G.randint(10,27)
        F=[(n,i,G.randint(0,4)) for i in range(n)]
        opts=[]
        for k in range(6 if j%2==0 else 7):
            u,v=G.sample(range(n),2);w=G.randint(-4,9)
            case=G.randrange(3)
            b=[(v,u,G.randint(-4,9))] if case==0 else [(u,v,w-G.randint(0,4))]
            if case==2:b.append((v,u,G.randint(-7,1)))
            opts.append(([(u,v,w)],b))
        y,Ci=pruned(d,F,opts,H)
        assert y==exact(d,F,opts,H)
        C.update(Ci);C['programs_by_enumeration']+=1<<len(opts);C['roots']+=1
        C['no_feasible_program']+=y is None;C['separate_extrema']+=bool(y and y[0]!=y[1])
    atomic(a.out,dict(route='disjunctive_temporal_exact_extrema',controls=C,
      false_union_optimum=dict(actual=5,mutually_exclusive_union=9),
      limits='Explicit input choices are assumptions. No guarantee candidates cover human language. Conjunction of mutually exclusive interpretations can give an unattainable bound; report attained endpoints only. Mixed direction supported. Strong-union upper relaxation drops deadlines only while bounding every feasible program by stated common deadline.'))
if __name__=='__main__':main()

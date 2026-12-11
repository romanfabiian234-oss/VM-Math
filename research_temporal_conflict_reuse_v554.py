"""Reuse proof-checked inconsistent decision subsets rather than replay all branches."""
import argparse,itertools
from collections import Counter
from pathlib import Path
from random import Random
from time import process_time_ns
from experiment_queue import atomic
from research_temporal_contradiction_core_v547 import cycle_receipt,verify
from research_typed_temporal_bounds_v545 import closure

def solve(d,F,groups,H,learn,order):
    S=Counter();n=len(d)
    F=F+[(i,n,x-H) for i,x in enumerate(d)]
    base={f'f{i}':r for i,r in enumerate(F)}
    catalog={}
    for i,clause in enumerate(groups):
        for j,alternative in enumerate(clause):
            for t,r in enumerate(alternative):
                catalog[(i,j,t)]=r
    nogoods={}
    hist=Counter()
    def rec(j,ed,prefix,code):
        S['nodes']+=1
        if learn and any(code&m==m for m in nogoods):
            S['skipped_with_verified_conflict']+=1
            S['infeasible_assignments_covered']+=1<<(len(groups)-j);return
        S['closures']+=1
        A=closure(n+1,ed.values())
        if A is None:
            S['infeasible_assignments_covered']+=1<<(len(groups)-j)
            if learn:
                recp=cycle_receipt(n+1,ed)
                assert verify(ed,recp)
                derived=0
                for k in recp:
                    if type(k) is tuple:
                        i,b,t=k;derived|=1<<(2*i+b)
                # Validate the certificate on only its named constraint sources.
                on={k:(catalog[k] if type(k) is tuple else base[k]) for k in recp}
                assert verify(on,recp) and closure(n+1,on.values()) is None and code&derived==derived
                for m in list(nogoods):
                    if m&derived==derived:del nogoods[m]
                assert not any(m&derived==m for m in nogoods)
                nogoods[derived]=(recp,on)
                S['verified_conflicts_learned']+=1
            return
        if j==len(groups):
            hist[max(A[n][i]+d[i] for i in range(n))]+=1;return
        k=order[j]
        for b,p in enumerate(groups[k]):
            nu=ed|{(k,b,t):r for t,r in enumerate(p)}
            rec(j+1,nu,prefix+[(k,b)],code|(1<<(2*k+b)))
    rec(0,base,[],0)
    assert sum(hist.values())+S['infeasible_assignments_covered']==1<<len(groups)
    return S,hist,nogoods

def flat(d,f,groups,H):
    n=len(d);S=Counter()
    for branch in itertools.product(*groups):
        G=closure(n+1,list(f)+[(i,n,x-H) for i,x in enumerate(d)]+[z for t in branch for z in t])
        if G is not None:S[max(G[n][i]+d[i] for i in range(n))]+=1
    return S
def make(g,n,k):
    d=[g.randint(1,9) for _ in range(n)]
    H=g.randint(11,22);f=[(n,i,g.randint(0,3)) for i in range(n)]
    groups=[]
    for q in range(k):
        u,v=g.sample(range(n),2)
        p,q=g.randrange(-3,9),g.randrange(-3,9)
        groups.append(([(u,v,p)],[(v,u,q)]))
    order=list(range(k));g.shuffle(order)
    return d,f,groups,H,order
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    results={};g=Random(554)
    for k,num in ((6,70),(10,32),(13,12)):
        s=Counter();ta=0;tb=0;roots={}
        for j in range(num):
            D,F,G,H,O=make(g,8 if k<13 else 10,k)
            orders=(False,True) if j%2==0 else (True,False);pair={}
            for q in orders:
                x=process_time_ns();pair[q]=solve(D,F,G,H,q,O);dt=process_time_ns()-x
                if q:tb+=dt
                else:ta+=dt
            A,x,_=pair[False];B,y,ns=pair[True]
            assert x==y
            if k==6:assert x==flat(D,F,G,H)
            s['without_reuse']+=A['closures'];s['with_reuse']+=B['closures']
            s['infeasible_skips_by_receipt']+=B['skipped_with_verified_conflict']
            s['learned_verified_conflicts']+=B['verified_conflicts_learned']
            s['controls']+=1;s['nonempty']+=bool(x)
            s['root_speedups_by_closure_count']+=B['closures']<A['closures']
        results[k]=dict(counts=s,total_cpu_time_ms_no_reuse=round(ta/1e6,3),total_cpu_time_ms_with_reuse=round(tb/1e6,3))
    atomic(a.out,dict(route='verified_temporal_conflict_reuse',results=results,
       constraints='Each reusable receipt names fixed premises and decisions that formed a positive-weight closed path. All named edge values are unchanged within a root. Superset decisions inherit inconsistency; not valid across roots or after premise replacement. Numeric histogram preserves multiplicity across interpretations. Inputs generated, no source text or model fit.'))
if __name__=='__main__':main()

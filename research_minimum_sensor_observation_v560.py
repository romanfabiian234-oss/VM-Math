"""Select fixed observable signals for one guaranteed action and verify exact cost."""
import argparse,itertools
from collections import Counter
from pathlib import Path
from random import Random
from experiment_queue import atomic
from research_single_action_greedy_policy_v557 import greedy

def formula(O,D):
    """For every world choose a legal time separating every incompatible world."""
    out=[]
    for i,(o,allowed) in enumerate(zip(O,D)):
        X=[]
        for (t,) in sorted(allowed):
            ds=[]
            for j,r in enumerate(O):
                if (t,) in D[j]:continue
                ms=sum(1<<k for k,(a,b) in enumerate(zip(o,r)) if a!=b and min(a,b)<=t)
                if not ms:break
                ds.append(ms)
            else:
                # Each set is a disjunction: one distinguishing channel suffices.
                X.append(tuple(sorted(set(ds),key=lambda z:(z.bit_count(),z))))
        out.append(tuple(X))
    return tuple(out)

def legal(P,M):
    return all(any(all(mask&M for mask in t) for t in f) for f in P)

def branch(P,cost):
    assert min(cost)>0
    if any(not f for f in P):return None,0
    V=set();best=None
    def weight(M):return sum(x for i,x in enumerate(cost) if M>>i&1)
    def search(M):
        nonlocal best
        if M in V:return
        V.add(M);cur=weight(M)
        if best is not None and cur>=best[0]:return
        clauses=[]
        for times in P:
            first=[next((p for p in r if not p&M),0) for r in times]
            if 0 in first:continue
            q=0
            for p in first:q|=p
            assert q and not q&M
            clauses.append(q)
        if len(clauses)==0:
            best=(cur,M);return
        # One unhit disjunction from EACH possible time in a failed world;
        # their union must contribute at least one sensor in any extension.
        critical=min(clauses,key=lambda q:(q.bit_count(),q))
        bits=[i for i in range(len(cost)) if critical>>i&1]
        for i in sorted(bits,key=lambda i:(cost[i],i)):search(M|(1<<i))
    search(0)
    return best,len(V)

def select(O,mask):
    return [tuple(x for k,x in enumerate(o) if mask>>k&1) for o in O]

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    C=Counter();g=Random(560)
    # Reduced 15-minute grid of the reference case: fixed presence only, not signal delay.
    Q=[(c,c+x,c+y) for c in (2,3,4) for x in (2,4,6) for y in (8,10,12)]
    A=[{(t,) for t in range(17) if 4<=o[-1]-t<=8} for o in Q]
    Qcost=(5,1,2);ref,s=branch(formula(Q,A),Qcost)
    assert ref==(5,1) and greedy(select(Q,1),16,A,0)[0] is not None
    for r in range(165):
        n=g.randint(4,9);K=g.randint(5,10);T=g.randint(6,11)
        O=[tuple(g.randrange(T+2) for _ in range(K)) for _ in range(n)]
        D=[{(t,) for t in range(T+1) if g.random()<.33} for o in O]
        costs=[g.randint(1,10) for _ in range(K)];P=formula(O,D)
        val,visit=branch(P,costs);baseline=None
        for M in range(1<<K):
            ok=legal(P,M)
            x=greedy(select(O,M),T,D,0)[0] is not None
            assert ok==x
            if x:
                w=sum(c for j,c in enumerate(costs) if M>>j&1)
                if baseline is None or w<baseline:baseline=w
        assert (val is None and baseline is None) or (baseline==val[0] and legal(P,val[1]))
        C['roots']+=1;C['all_subsets_independent_check']+=1<<K
        C['states']+=visit;C['possible']+=bool(val)
        C['requires_nonempty_observation_set']+=bool(val and val[0]>0)
    atomic(a.out,dict(route='least_cost_preselected_observability',controls=C,
      reference=dict(minimum_cost=ref[0],requires_shared_timing_signal=True,catalogue_costs=Qcost,branch_states=s),
      scope='Original finite information-selection objective on the published causal scenario; signal costs are authored. Assumes exact one-time action, finite exogenous worlds, fixed selection before arrival, and no effect on worlds. Cost optimum is compared to independent policy enumeration over every subset. Does not select contingent sensors or change the resource/permission model.'))
if __name__=='__main__':main()

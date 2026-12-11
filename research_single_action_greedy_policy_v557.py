"""Exact first safe action theorem with auditable impossible-world receipts."""
import argparse,itertools
from collections import Counter,defaultdict
from pathlib import Path
from random import Random
from experiment_queue import atomic
from research_observation_quantifier_schedule_v555 import policy_search,compatibility

def greedy(O,T,D,lag):
    remaining=set(range(len(O))); chosen={};witness={}
    for t in range(T+1):
        hist=defaultdict(list)
        # After a class acts every refinement of it has already acted.
        for i in sorted(remaining):
            h=tuple(v if v+lag<=t else None for v in O[i]);hist[h].append(i)
        for ids in hist.values():
            if all((t,) in D[i] for i in ids):
                for i in ids:chosen[i]=t;remaining.remove(i)
            else:
                # a world still at tick t refusing the action permits a negative receipt
                j=next(i for i in ids if (t,) not in D[i])
                for i in ids:witness[i,t]=j
    if remaining:
        i=min(remaining);proof={t:witness[i,t] for t in range(T+1) if (t,) in D[i]}
        return None,(i,proof)
    return chosen,None

def verify(O,T,D,lag,output):
    chosen,proof=output
    def h(i,t):return tuple(v if v+lag<=t else None for v in O[i])
    if chosen is not None:
        if set(chosen)!=set(range(len(O))):return False
        for i,t in chosen.items():
            if (t,) not in D[i] or not 0<=t<=T:return False
            for j,u in chosen.items():
                if t!=u and h(i,min(t,u))==h(j,min(t,u)):return False
        return True
    i,P=proof
    if i not in range(len(O)) or set(P)!={x[0] for x in D[i]}:return False
    return all(j in range(len(O)) and h(i,t)==h(j,t) and (t,) not in D[j] for t,j in P.items())

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    g=Random(557);C=Counter()
    for _ in range(820):
        num=g.randint(2,11);T=g.randint(3,12);k=g.randint(1,3)
        O=[tuple(g.randint(0,T+2) for j in range(k)) for i in range(num)]
        # Generate arbitrary allowed sets, not just intervals, with both common and idiosyncratic times.
        mine={t for t in range(T+1) if g.random()<.18};D=[]
        for row in O:
            D.append({(t,) for t in range(T+1) if (t in mine and g.random()<.55) or g.random()<.39})
        lag=g.randint(0,3);out=greedy(O,T,D,lag);ok=out[0] is not None
        assert verify(O,T,D,lag,out)
        assert ok==policy_search(O,T,1,D,lag)==compatibility(O,D,lag)
        C['roots']+=1;C['feasible']+=ok
        if not ok:
            i,m=out[1]
            if m:
                l=m.copy();l.pop(next(iter(l)))
                assert not verify(O,T,D,lag,(None,(i,l)))
                C['mutated_receipts_rejected']+=1
                C['negative_witness_times']+=len(m)
    atomic(a.out,dict(route='single_action_first_safe_policy',controls=C,
      theorem='With exactly one choice of action time, exogenous observations and a finite clock, take it the first time it is legal in all observationally indistinguishable worlds. A positive policy specifies an action time in each world with indistinguishability checking. A negative receipt names one world and, for each of its legal times, a world with the same known history that forbids that time. This is not a multi-action greedy policy.'))
if __name__=='__main__':main()

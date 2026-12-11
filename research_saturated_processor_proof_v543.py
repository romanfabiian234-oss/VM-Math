"""Proof-carrying saturated two-processor lower bound."""
import argparse
from itertools import permutations
from pathlib import Path
from random import Random
from experiment_queue import atomic
from research_expert_schedule_goal_scope_v541 import ROOTS,timegrid,verify

def partitions(d,H):
    # Symmetry: task 0 lies in machine 0's list.
    n=len(d);a=[]
    for m in range(1,1<<n,2):
        x=tuple(i for i in range(n) if m>>i&1)
        if sum(d[i] for i in x)==H:a.append((x,tuple(i for i in range(n) if not m>>i&1)))
    return tuple(a)
def exhaustive(d,p,H,P):
    depth=0; valid=0
    for X,Y in P:
        for x in permutations(X):
            starts={}
            t=0
            for i in x:starts[i]=t;t+=d[i]
            for y in permutations(Y):
                t=0
                for i in y:starts[i]=t;t+=d[i]
                assert t==H
                depth+=1
                valid+=all(starts[j]+d[j]<=starts[i] for i in range(len(d)) for j in p[i])
    return valid,depth

def options(d,p,Q,e):
    u=[sum(d[i] for i in q if e[i]>=0) for q in Q]
    j=0 if u[0]<=u[1] else 1;t=u[j]
    return [(i,t+d[i]) for i in Q[j] if e[i]<0 and all(0<=e[q]<=t for q in p[i])]
def produce(d,p,P):
    seen=set();n=len(d); states=0
    def rec(Q,E):
        nonlocal states
        if -1 not in E:return E
        key=Q,E
        if key in seen:return None
        states+=1
        for i,f in options(d,p,Q,E):
            W=rec(Q,E[:i]+(f,)+E[i+1:])
            if W is not None:return W
        seen.add(key)
        return None
    for q in P:
        v=rec(q,(-1,)*n)
        if v is not None:return tuple(t-e for t,e in zip(v,d)),None,states
    return None,seen,states

def check(d,p,H,P,S):
    # Replay partition completeness independently via combinations rather than masks.
    from itertools import combinations
    n=len(d);N=tuple(range(n));P=set(P)
    exact={((0,)+x,tuple(i for i in N if i!=0 and i not in x))
     for j in range(n) for x in combinations(N[1:],j) if d[0]+sum(d[i] for i in x)==H}
    if sum(d)!=2*H or P!=exact:return False
    reached=set()
    def go(Q,E):
        k=Q,E
        if k not in S or all(t>=0 for t in E):return False
        if k in reached:return True
        reached.add(k)
        # Machine totals are inferred from finished selections. At chosen smallest
        # start time (ties map to machine 0) all actual eligible continuations
        # are checked; event chronology plus d_i>0 forces predecessors earlier.
        ends=[[E[i] for i in q if E[i]>=0] for q in Q]
        times=[max(xs,default=0) for xs in ends]
        t,m=min((z,i) for i,z in enumerate(times))
        for j in Q[m]:
            if E[j]!=-1 or any(E[i]<0 or E[i]>t for i in p[j]):continue
            v=list(E);v[j]=t+d[j]
            if not go(Q,tuple(v)):return False
        return True
    return all(go(q,(-1,)*n) for q in P) and reached==S

def compare(d,p):
    assert min(d)>0 and sum(d)%2==0
    H=sum(d)//2;P=partitions(d,H);v,S,count=produce(d,p,P)
    actual=timegrid(d,p,2,H)
    assert (v is None)==(actual is None)
    rejects=0
    if v is not None:assert verify(d,p,2,v)==H
    else:
        assert check(d,p,H,P,S)
        if P:
            assert not check(d,p,H,P[1:],S);rejects+=1
        if S:
            assert not check(d,p,H,P,S-{next(iter(S))});rejects+=1
    return v is not None,len(P),count,rejects,P
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',type=Path,required=True);a.add_argument('--threads',type=int,required=True)
    z=a.parse_args()
    control=Random(543);stats={'positive':0,'negative':0,'proof_mutations_rejected':0}
    d,p=ROOTS['lippman-7.5-1']
    exists,parts,states,rejected,P=compare(d,p)
    valid,checked=exhaustive(d,p,sum(d)//2,P)
    assert not exists and not valid and verify(d,p,2,timegrid(d,p,2,sum(d)//2+1))==sum(d)//2+1
    for i in range(300):
        n=control.randint(3,7);D=[control.randint(1,8) for _ in range(n)]
        D[-1]+=sum(D)%2
        G=[[j for j in range(k) if control.random()<.27] for k in range(n)]
        ok,_,_,bad,_=compare(D,G)
        stats['positive' if ok else 'negative']+=1
        stats['proof_mutations_rejected']+=bad
    atomic(z.out,dict(route='saturated_workload_certificate',case=dict(failed_horizon=sum(d)//2,verified_optimum=sum(d)//2+1,
      balanced_partitions=parts,certificate_states=states,full_machine_orders_independently_rejected=checked,
      condition='Nonpreemptive identical two-machine schedule, all durations strictly positive, no release constraints, no idling possible at exact work saturation.'),controls=stats))
if __name__=='__main__':main()

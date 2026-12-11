"""Independent certificates for source-bound scheduling, not benchmark fit."""
import argparse,itertools,math
from functools import lru_cache
from pathlib import Path
from experiment_queue import atomic

# Human source table facts only: David Lippman Math in Society §7.5 #1,#2;
# MIT OCW 1.204 (2010), PSet 5 Table 1. Resource caps for MIT are our controls.
ROOTS={
 'lippman-7.5-1':([3,4,7,6,5,5,4],[[],[],[],[0,1],[1],[3,4],[4]]),
 'lippman-7.5-2':([3,4,7,6,5,5,4],[[],[],[],[0],[0],[1],[3,4]]),
 'mit-1.204-s10-ps5-t1':([4,3,8,7,9,12,2,5,6],[[],[],[0],[0],[1,2],[1,2],[3,4],[3,4],[5,6]]),
}
def basics(d,p):
    n=len(d)
    assert all(len(set(p[i]))==len(p[i]) and all(u<i for u in p[i]) for i in range(n))
    early=[0]*n
    for i in range(n):early[i]=max((early[j]+d[j] for j in p[i]),default=0)
    rev=[[] for i in range(n)]
    for i in range(n):
        for j in p[i]:rev[j].append(i)
    tail=[0]*n
    for i in reversed(range(n)):tail[i]=d[i]+max((tail[j] for j in rev[i]),default=0)
    return early,rev,tail,max(tail)

def timegrid(d,p,k,H):
    """Integer starts, explicit half-open period occupancy, exact feasibility at H."""
    n=len(d);early,rev,tail,c=basics(d,p)
    start=[-1]*n;load=[0]*H
    def rec(todo):
        if not todo:return tuple(start)
        feasible={}
        for i in todo:
            L=max([early[i]]+[start[u]+d[u] for u in p[i] if start[u]>=0])
            U=min([H-tail[i]]+[start[v]-d[i] for v in rev[i] if start[v]>=0])
            candidates=[t for t in range(L,U+1) if max(load[t:t+d[i]],default=0)<k]
            if not candidates:return None
            feasible[i]=candidates
        i=min(todo,key=lambda j:(len(feasible[j]),-d[j],j))
        for t in feasible[i]:
            start[i]=t
            for q in range(t,t+d[i]):load[q]+=1
            s=rec(todo-{i})
            for q in range(t,t+d[i]):load[q]-=1
            start[i]=-1
            if s is not None:return s
        return None
    return rec(frozenset(range(n)))

def jumping_events(d,p,k):
    """Enumerate all feasible event starts, allowing idle slots."""
    n=len(d);full=(1<<n)-1
    P=[sum(1<<j for j in parents) for parents in p]
    @lru_cache(None)
    def opt(done,running):
        if done==full:return 0
        taken=done|sum(1<<i for i,r in running)
        ready=[i for i in range(n) if not(taken>>i&1) and done&P[i]==P[i]]
        best=math.inf
        for m in range(min(k-len(running),len(ready))+1):
            for batch in itertools.combinations(ready,m):
                r=running+tuple((i,d[i]) for i in batch)
                if not r:continue
                step=min(t for i,t in r)
                nd=done|sum(1<<i for i,t in r if t==step)
                nr=tuple(sorted((i,t-step) for i,t in r if t>step))
                best=min(best,step+opt(nd,nr))
        return best
    return opt(0,()),opt.cache_info().currsize

def verify(d,p,k,s):
    assert s is not None and len(s)==len(d)
    finished=[s[i]+d[i] for i in range(len(d))]
    assert all(s[i]>=0 and all(finished[q]<=s[i] for q in p[i]) for i in range(len(d)))
    ordered=sorted([(x,1) for x in s]+[(x,-1) for x in finished]);peak=count=0
    for _,a in ordered:count+=a;peak=max(peak,count)
    assert count==0 and peak<=k
    return max(finished)

def priority(d,p,k,order):
    assert sorted(order)==list(range(len(d)))
    todo=set(order);s={};done=set();r=[];t=0;idle=0
    while todo or r:
        for f,i in r:
            if f==t:done.add(i)
        r=[(f,i) for f,i in r if f>t]
        for i in order:
            if len(r)==k:break
            if i in todo and all(j in done for j in p[i]):
                todo.remove(i);r.append((t+d[i],i));s[i]=t
        if not r:assert not todo;break
        q=min(f for f,i in r);idle+=(q-t)*(k-len(r));t=q
    assert t==verify(d,p,k,[s[i] for i in range(len(d))])
    return t,idle

def classify(d,p,k):
    early,_,tail,critical=basics(d,p)
    cp_by_enumeration=[]
    def extend(i,total):
        cp_by_enumeration.append(total+d[i])
        for j,x in enumerate(p):
            if i in x:extend(j,total+d[i])
    for i in range(len(d)):extend(i,0)
    assert critical==max(cp_by_enumeration)
    opt,states=jumping_events(d,p,k)
    W=timegrid(d,p,k,opt)
    assert verify(d,p,k,W)==opt and timegrid(d,p,k,opt-1) is None
    by_d=priority(d,p,k,sorted(range(len(d)),key=lambda j:(-d[j],j)))
    by_c=priority(d,p,k,sorted(range(len(d)),key=lambda j:(-tail[j],j)))
    return dict(ideal_critical=critical,load_lower=(sum(d)+k-1)//k,exact=opt,
                duration_list=by_d,critical_tail_list=by_c,event_states=states)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',type=Path,required=True);a.add_argument('--threads',type=int,required=True)
    q=a.parse_args();o={}
    for key,(d,p) in ROOTS.items():o[key]={k:classify(d,p,k) for k in (2,3)}
    atomic(q.out,dict(route='human_source_scheduling_goal_scope',results=o,
     notes='Precedence-only optimum and least limited-resource optimum are different goals, even on the same facts. Lippman #13/14/#19/20 specify two processors and a given heuristic; our three-processor cases and MIT resource caps are authored counterfactuals. Two exhaustive independent finite solvers agree. Half-open and integer times; integer durations imply integer earliest feasible starts after fixing machine orders.'))
if __name__=='__main__':main()

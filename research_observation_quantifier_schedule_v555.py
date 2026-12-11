"""Exact discrete distinction between knowing, reacting, and fixed schedules."""
import argparse,itertools
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from random import Random
from experiment_queue import atomic

def domains(W,T,m,edges):
    D=[]
    for w in W:
        vals=[]
        for a in itertools.product(range(T+1),repeat=m):
            t=(0,*w,*a)
            if all(t[v]-t[u]>=q for u,v,q in edges):vals.append(a)
        D.append(set(vals))
    return D

def policy_search(W,T,m,D,lag):
    if any(not x for x in D):return False
    @lru_cache(None)
    def start(t,prefix,ids):
        if t>T:return all(v>=0 for v in prefix)
        part=defaultdict(list)
        for i in ids:
            o=tuple(v if v+lag<=t else None for v in W[i]);part[o].append(i)
        return all(decide(t,prefix,tuple(sim)) for sim in part.values())
    def decide(t,prefix,ids):
        options=[j for j,x in enumerate(prefix) if x<0]
        for bits in itertools.product((0,1),repeat=len(options)):
            p=list(prefix)
            for j,on in zip(options,bits):
                if on:p[j]=t
            p=tuple(p)
            if all(any(all(x==b if x>=0 else b>t for x,b in zip(p,c)) for c in D[i]) for i in ids):
                if start(t+1,p,ids):return True
        return False
    return start(0,(-1,)*m,tuple(range(len(W))))

def compatibility(W,D,lag):
    # Independent method: pick one legal final schedule per world, ruling
    # out any pair requiring different actions while indistinguishable.
    if any(not x for x in D):return False
    def split(a,b):
        # First time observations diverge, by one world observing an earlier arrival.
        return min((min(x,y)+lag for x,y in zip(a,b) if x!=y),default=10**9)
    N=len(W); sep=[[split(x,y) for y in W] for x in W]
    def rec(dom):
        if not dom:return True
        i=min(dom,key=lambda j:(len(dom[j]),j))
        for x in sorted(dom[i]):
            nxt={}
            for j,candidates in dom.items():
                if i==j:continue
                S=tuple(y for y in candidates if all(a==b or min(a,b)>=sep[i][j] for a,b in zip(x,y)))
                if not S:break
                nxt[j]=S
            else:
                if rec(nxt):return True
        return False
    return rec(dict(enumerate(map(tuple,D))))

def classify(W,T,m,edges):
    D=domains(W,T,m,edges);weak=all(D);strong=bool(set.intersection(*D))
    d=[policy_search(W,T,m,D,lag) for lag in (0,1,2)]
    assert d==[compatibility(W,D,lag) for lag in (0,1,2)]
    assert weak>=d[0]>=d[1]>=d[2]>=strong
    return weak,*d,strong

def tests():
    W=((2,),(3,),(4,))
    e={'same_tick':[(1,2,0),(2,1,0)],
       'one_tick_after':[(1,2,1),(2,1,-1)],
       'one_tick_before':[(1,2,-1),(2,1,1)],
       'window_permits_common_time':[(1,2,0),(2,1,-2)],
       'deadline_excludes_a_world':[(1,2,1),(2,0,-4)]}
    v={x:classify(W,5,1,p) for x,p in e.items()}
    assert v=={'same_tick':(True,True,False,False,False),
               'one_tick_after':(True,True,True,False,False),
               'one_tick_before':(True,False,False,False,False),
               'window_permits_common_time':(True,True,True,True,True),
               'deadline_excludes_a_world':(False,False,False,False,False)}
    return v
def main():
    a=argparse.ArgumentParser();a.add_argument('--threads',type=int,required=True);a.add_argument('--out',type=Path,required=True);p=a.parse_args()
    got=tests();rnd=Random(555);C=Counter()
    for i in range(550):
        k=rnd.randint(1,2);m=rnd.randint(1,2);T=rnd.randint(3,6)
        options=[sorted(rnd.sample(range(1,T+1),rnd.randint(2,min(3,T)))) for _ in range(k)]
        W=tuple(itertools.product(*options));N=1+k+m
        E=[]
        for j in range(rnd.randint(2,8)):
            u,v=rnd.sample(range(N),2)
            if max(u,v)<=k:continue
            E.append((u,v,rnd.randint(-T,3)))
        a,b,c,d,e=classify(W,T,m,E)
        C['roots']+=1;C['weak']+=a;C['same_tick_dynamic']+=b;C['one_tick_dynamic']+=c
        C['two_tick_dynamic']+=d;C['strong']+=e;C['lag0_not_lag1']+=b and not c
        C['weak_not_lag0']+=a and not b;C['lag0_not_strong']+=b and not e
    atomic(p.out,dict(route='bounded_observation_schedule_quantifiers',controls=C,authored_examples=got,
     interpretation='Boolean order: every world individually feasible, one observation-adaptive policy with 0/1/2 ticks delay, one fixed schedule. Common finite grid, exogenous event times, labelled arrivals, deterministic policies, no action affects event durations. Same-tick observation is explicitly before action. No claim about polynomial general continuous STNUs.'))
if __name__=='__main__':main()

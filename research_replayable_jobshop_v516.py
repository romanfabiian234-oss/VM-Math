"""Independent verifier for branch/longest-path witnesses of infeasible job-shop horizons."""
import argparse,json,re
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict,Counter
from itertools import combinations
from time import process_time
from experiment_queue import atomic
from research_schedbench_binding_v510 import ZIP,content,instance

def flat(jobs):
    duration=[];by=defaultdict(list);edges=set();mm=[]
    for row in jobs:
        ids=[]
        for m,p in row:
            assert p>0
            by[m].append(len(duration));ids.append(len(duration));duration.append(p);mm.append(m)
        edges.update(zip(ids,ids[1:]))
    return duration,mm,edges,[p for gg in by.values() for p in combinations(gg,2)]
def data(d,E):
    N=len(d);adj=[[] for z in d];deg=[0]*N
    for a,b in sorted(E):adj[a].append(b);deg[b]+=1
    order=[i for i,v in enumerate(deg) if v==0];fr=[0]*N;src=[None]*N;k=0
    while k<len(order):
        x=order[k];k+=1
        for j in adj[x]:
            z=fr[x]+d[x]
            if z>fr[j]:fr[j]=z;src[j]=x
            deg[j]-=1
            if not deg[j]:order.append(j)
    if k<N:
        state=[0]*N;path=[]
        def find(i):
            state[i]=1;path.append(i)
            for y in adj[i]:
                if state[y]==1:return path[path.index(y):]+[y]
                if state[y]==0:
                    z=find(y)
                    if z:return z
            state[i]=2;path.pop();return None
        for i in range(N):
            if not state[i]:
                c=find(i)
                if c:return None,('cycle',c)
        raise AssertionError
    end=max(range(N),key=lambda i:fr[i]+d[i]);x=end;hist=[]
    while x is not None:hist.append(x);x=src[x]
    tail=d[:];go=[0]*N
    for i in reversed(order):
        for j in adj[i]:
            tail[i]=max(tail[i],d[i]+tail[j]);go[i]|=go[j]|1<<j
    return (fr,tail,go),('path',list(reversed(hist)))

def prove(jobs,h):
    d,mm,base,options=flat(jobs);visited=0
    def rec(E):
        nonlocal visited
        visited+=1
        m,receipt=data(d,E)
        if m is None or sum(d[i] for i in receipt[1])>h:return receipt
        fr,tail,go=m;cand=[]
        for a,b in options:
            if (go[a]>>b)&1 or (go[b]>>a)&1:continue
            x=fr[a]+d[a]+tail[b];y=fr[b]+d[b]+tail[a]
            cand.append((min(x,y)>h,max(x,y)>h,max(x,y),min(x,y),a,b))
        if not cand:return None
        _,_,_,_,a,b=max(cand)
        left=rec(E|{(a,b)})
        if left is None:return None
        right=rec(E|{(b,a)})
        if right is None:return None
        return ('split',a,b,left,right)
    return rec(base),visited

def check(jobs,h,proof):
    d,mm,base,_=flat(jobs);stats=Counter()
    def rec(P,seen):
        if not isinstance(P,(tuple,list)) or not P:return False
        k=P[0];stats[k]+=1
        if k in ('path','cycle') and len(P)==2:
            a=P[1]
            if not isinstance(a,(tuple,list)) or not a or any(type(i)!=int or not 0<=i<len(d) for i in a):return False
            good=all((x,y) in seen for x,y in zip(a,a[1:]))
            if k=='path':return good and len(set(a))==len(a) and sum(d[i] for i in a)>h
            return good and len(a)>1 and a[0]==a[-1]
        if k=='split' and len(P)==5:
            _,u,v,left,right=P
            if any(type(x)!=int or not 0<=x<len(d) for x in [u,v]) or u==v or mm[u]!=mm[v] or ((u,v) in seen or (v,u) in seen):return False
            return rec(left,seen|{(u,v)}) and rec(right,seen|{(v,u)})
        return False
    return rec(proof,base),stats

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--zip',type=Path,required=True)
    p.add_argument('--targets',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    h=json.loads(a.targets.read_text())['decisions'][0]['target'];content(a.zip,ZIP)
    with ZipFile(a.zip) as z:j=instance(z.read(next(n for n in z.namelist() if n.endswith('/instances/ft06'))))
    t=process_time();P,n=prove(j,h);prep=process_time()-t;t=process_time();ok,stats=check(j,h,P);replay=process_time()-t
    assert ok and stats['split']+stats['path']+stats['cycle']==n
    assert not check(j,h,('path',[0]))[0] and not check(j,h,P[:-1])[0]
    assert not check(j,h+1,P)[0] # the adjacent feasible horizon cannot share this proof
    cert=a.out.with_suffix('.proof.json');atomic(cert,P)
    atomic(a.out,dict(route='replayable_jobshop_horizon_infeasibility',horizon=h,checked=ok,counts=stats,search_nodes=n,
      construction_cpu_s=prep,verification_cpu_s=replay,invalid_controls_rejected=3,
      notes='Each internal node branches on both possible positive-duration orders of two operations on one machine. Each leaf is a fixed-arc cycle or a precedence path whose total duration exceeds the target. Checker does not rerun the scheduler or trust published BKS.'))
if __name__=='__main__':main()

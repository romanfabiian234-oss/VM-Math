"""Exact positive-duration job shop using active schedules, with independent tiny oracle."""
import argparse,json
from pathlib import Path
from zipfile import ZipFile
from random import Random
from itertools import permutations,product
from collections import defaultdict
from time import process_time
from experiment_queue import atomic
from research_schedbench_binding_v510 import ZIP,content,instance
from research_schedbench_verified_dispatch_v512 import verify,independent,dispatch

def exact(jobs):
    n=len(jobs);M=1+max(m for j in jobs for m,p in j);assert all(p>0 for j in jobs for m,p in j)
    H=[0]*n;J=[0]*n;R=[0]*M;X=[[] for j in jobs]
    ub,ans=min(((verify(jobs,a),a) for a in [dispatch(jobs,i) for i in range(3)]),key=lambda q:q[0])
    initial=ub;seen=set();nodes=0;pruned=0;duplicate=0;solutions=0
    tails=[];seq=[]
    for job in jobs:
        ts=[0]*(len(job)+1)
        for k in range(len(job)-1,-1,-1):ts[k]=ts[k+1]+job[k][1]
        tails.append(ts)
        seq.append([[(m,p,ts[k]-ts[z],ts[z+1]) for z,(m,p) in enumerate(job) if z>=k] for k in range(len(job)+1)])
    def visit():
        nonlocal nodes,pruned,duplicate,solutions,ub,ans
        nodes+=1
        if max(J[i]+tails[i][H[i]] for i in range(n))>=ub:
            pruned+=1;return
        key=(tuple(H),tuple(J),tuple(R))
        if key in seen:duplicate+=1;return
        seen.add(key)
        busy=[0]*M;ear=[10**15]*M;after=[10**15]*M
        op=[]
        for i,k in enumerate(H):
            if k>=len(jobs[i]):continue
            m,p=jobs[i][k];s=max(J[i],R[m]);op.append((s+p,s,i,m,p))
            for a,b,d,e in seq[i][k]:
                busy[a]+=b
                ear[a]=min(ear[a],J[i]+d)
                after[a]=min(after[a],e)
        if not op:
            solutions+=1;ub=max(J);ans=[z[:] for z in X];return
        if max((max(R[m],ear[m])+busy[m]+after[m] if busy[m] else R[m]) for m in range(M))>=ub:
            pruned+=1;return
        first=min(op);best_finish=first[0];active_m=first[3]
        conflict=sorted((v for v in op if v[3]==active_m and v[1]<best_finish),
                        key=lambda q:(q[0]+tails[q[2]][H[q[2]]+1],q[0],q[2]))
        for f,s,i,m,p in conflict:
            a,b=J[i],R[m];J[i]=R[m]=f;X[i].append(s);H[i]+=1
            visit()
            H[i]-=1;X[i].pop();J[i]=a;R[m]=b
    visit()
    assert verify(jobs,ans)==ub and independent(jobs,ans)==ub
    return ub,ans,dict(start_upper=initial,nodes=nodes,states=len(seen),pruned=pruned,duplicates=duplicate,improvements=solutions)

def permutations_oracle(jobs):
    by=defaultdict(list);d={}
    for i,j in enumerate(jobs):
        for k,(m,p) in enumerate(j):by[m].append((i,k));d[i,k]=p
    best=None
    for alternatives in product(*(list(permutations(x)) for x in by.values())):
        preds={z:set() for z in d}
        for i,row in enumerate(jobs):
            for j in range(1,len(row)):preds[i,j].add((i,j-1))
        for m in alternatives:
            for j,k in zip(m,m[1:]):preds[k].add(j)
        times={}
        while len(times)<len(d):
            can=[j for j,a in preds.items() if j not in times and all(z in times for z in a)]
            if not can:break
            for j in can:times[j]=d[j]+max((times[k] for k in preds[j]),default=0)
        if len(times)==len(d):
            z=max(times.values());best=z if best is None else min(best,z)
    return best

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--zip',type=Path,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    r=Random(514);controls=0
    for i in range(90):
        n=r.randrange(2,4);m=r.randrange(2,4)
        j=[list(zip(r.sample(range(m),m),[r.randrange(1,7) for k in range(m)])) for _ in range(n)]
        assert exact(j)[0]==permutations_oracle(j);controls+=1
    content(a.zip,ZIP)
    with ZipFile(a.zip) as z:
        f=next(n for n in z.namelist() if n.endswith('/instances/ft06'))
        j=instance(z.read(f))
    t=process_time();score,schedule,stats=exact(j);elapsed=process_time()-t
    atomic(a.out,dict(route='independent_ft06_active_schedule_optimum',exact_optimum=score,stats=stats,verified=verify(j,schedule)==score,
      elapsed_cpu_s=elapsed,exhaustive_small_controls=controls,
      notes='Giffler–Thompson active-schedule branching: conflict set on the earliest-completion machine. Carry only monotone job/machine lower bounds. No benchmark BKS participates in search; final comparison is separate. Positive durations only.'))
if __name__=='__main__':main()

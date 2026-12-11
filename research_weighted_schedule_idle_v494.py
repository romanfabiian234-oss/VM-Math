"""Subset/time DP for nonpreemptive single-oven scheduling with optional idle."""
import argparse
from itertools import product,permutations
from pathlib import Path
from random import Random
from time import process_time
from experiment_queue import atomic
from research_orqa_goal_witness_v492 import sched,objective

INF=10**14

def solve(jobs,mode):
    """Integer nonnegative due dates and durations; finite optimum with backtracking witness."""
    if any(p<=0 or d<0 or w<0 for p,d,w in jobs):raise ValueError
    n=len(jobs);top=(1<<n)-1; horizon=max(d for p,d,w in jobs)+sum(p for p,d,w in jobs)
    dp=[None]*(top+1);dp[0]=[0]*(horizon+1)
    prev=[None]*(top+1)
    for mask in range(1,top+1):
        raw=[INF]*(horizon+1);rparent=[None]*(horizon+1)
        for i,(p,d,w) in enumerate(jobs):
            if not (mask>>i)&1:continue
            value=dp[mask^(1<<i)]
            for t in range(p,horizon+1):
                if value[t-p]==INF:continue
                early=t-d
                penalty=w*max(0,early) if mode=='weighted_late' else abs(early)
                z=value[t-p]+penalty
                if z<raw[t]:raw[t]=z;rparent[t]=(i,t-p)
        b=INF;k=None;par=[]
        for j,x in enumerate(raw):
            if x<b:b=x;k=rparent[j]
            raw[j]=b;par.append(k)
        dp[mask]=raw;prev[mask]=par
    mask=top;t=horizon;out=[]
    while mask:
        i,start=prev[mask][t]
        out.append((i,start,start+jobs[i][0]))
        t=start;mask^=1<<i
    out.reverse()
    val=verify(jobs,mode,out)
    assert val==dp[top][horizon]
    return val,out,horizon

def verify(jobs,mode,out):
    if len(out)!=len(jobs) or {i for i,_,_ in out}!=set(range(len(jobs))):return None
    e=0;z=0
    for i,s,f in out:
        p,d,w=jobs[i]
        if s<e or f!=s+p:return None
        e=f;z+=(w*max(0,f-d) if mode=='weighted_late' else abs(f-d))
    return z

def brute(jobs,mode):
    h=max(d for p,d,w in jobs)+sum(p for p,d,w in jobs)
    n=len(jobs);best=INF
    for seq in permutations(range(n)):
        for starts in product(range(h),repeat=n):
            v=verify(jobs,mode,[(j,s,s+jobs[j][0]) for j,s in zip(seq,starts)])
            if v is not None and starts[-1]+jobs[seq[-1]][0]<=h:
                best=min(best,v)
    return best

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    # Example: start late to finish just at demand; ordinary tardiness already zero if early.
    small=((1,5,2),(1,9,1));abs_idle=solve(small,'absolute');abs_n=min(objective(x,small,'absolute') for x in permutations(range(2)))
    assert abs_idle[0]==0 and abs_n==11
    r=Random(494);small_checks=0;checked=0;helped=0
    for i in range(520):
        n=r.randrange(2,7);job=tuple((r.randrange(1,6),r.randrange(0,23),r.randrange(1,8)) for j in range(n))
        w,order,h=solve(job,'weighted_late');z,_,_=solve(job,'absolute')
        assert w==sched(job)[0]
        ref=min(objective(x,job,'absolute') for x in permutations(range(n)))
        assert z<=ref;helped+=z<ref;checked+=1
        if i<70:
            d=tuple((r.randrange(1,4),r.randrange(0,6),r.randrange(1,6)) for j in range(r.randrange(2,4)))
            for mode in ('weighted_late','absolute'):
                assert solve(d,mode)[0]==brute(d,mode);small_checks+=1
    larger=[];rng=Random(4941)
    for n in (9,11,13):
        js=tuple((rng.randrange(2,10),rng.randrange(4,81),rng.randrange(1,11)) for j in range(n))
        t=process_time();vx,plan,hs=solve(js,'absolute');ms=(process_time()-t)*1000
        assert verify(js,'absolute',plan)==vx
        larger.append(dict(n=n,horizon=hs,optimum=vx,cpu_ms=ms))
    atomic(a.out,dict(route='deadline_idle_explicit_objective',small_instance_with_idle_abs_optimum=0,
       same_instance_without_idle_abs=abs_n,generated_full_cases=checked,brute_small_modal_pairs=small_checks,abs_improved_by_idle=helped,
       scaled_exact_controls=larger,notes='Integer nonpreemptive single machine; no release times. Due-date horizon plus total duration suffices: after the latest due date no penalty benefits from further waiting, so delete idle time there. Distinguish this from models with release times.'))
if __name__=='__main__':main()

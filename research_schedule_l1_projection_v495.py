"""Exact idle optimization for a fixed known order, absolute deviations."""
import argparse,heapq
from pathlib import Path
from random import Random
from time import process_time
from experiment_queue import atomic
from research_weighted_schedule_idle_v494 import verify

def solve(rows):
    heap=[];fit=[];pref=[];t=0
    for p,d in rows:
        if p<=0 or d<0:raise ValueError
        t+=p;pref.append(t)
        a=max(0,d-t) # for allowed nonnegative delays, clipping only removes known additive constant
        heapq.heappush(heap,-a);heapq.heappush(heap,-a);heapq.heappop(heap)
        fit.append(-heap[0])
    for j in range(len(fit)-2,-1,-1):fit[j]=min(fit[j],fit[j+1])
    end=[a+b for a,b in zip(pref,fit)]
    score=sum(abs(e-d) for e,(p,d) in zip(end,rows))
    cert=[(j,e-p,e) for j,(e,(p,d)) in enumerate(zip(end,rows))]
    assert verify([(p,d,1) for p,d in rows],'absolute',cert)==score
    return score,cert

def independent_dp(rows):
    horizon=max(d for _,d in rows)+sum(p for p,_ in rows)
    prev=[0]*(horizon+1)
    INF=10**15
    for p,d in rows:
        cur=[INF]*(horizon+1);best=INF
        for t in range(p,horizon+1):
            best=min(best,prev[t-p]+abs(t-d));cur[t]=best
        prev=cur
    return min(prev)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    rng=Random(495);directions=0;checked=0
    for i in range(3300):
        n=rng.randrange(1,30);jobs=tuple((rng.randrange(1,19),rng.randrange(0,160)) for j in range(n))
        score,c=solve(jobs)
        assert score==independent_dp(jobs)
        checked+=1
        directions+=int(any(v[1]>(c[j-1][2] if j else 0) for j,v in enumerate(c)))
    mid=tuple((rng.randrange(1,9),rng.randrange(10,6200)) for j in range(760))
    t=process_time();h,_=solve(mid);fast=(process_time()-t)*1000
    t=process_time();g=independent_dp(mid);slow=(process_time()-t)*1000
    assert h==g
    big=tuple((rng.randrange(1,12),rng.randrange(1,10**9)) for j in range(20000))
    t=process_time();sc,c=solve(big);bigs=(process_time()-t)*1000
    atomic(a.out,dict(route='fixed_order_isotonic_idle',checked_cases=checked,case_count_with_nonzero_idle=directions,
       scaled_grid_consistency={'jobs':len(mid),'score':g,'time_grid_cpu_ms':slow,'isotonic_cpu_ms':fast},
       large_horizon_exact={'jobs':len(big),'score':sc,'isotonic_cpu_ms':bigs},
       notes='Fixed order only; not proof of optimal order. Subtract prefix processing, making cumulative idle nonnegative and nondecreasing. An exact L1 isotonic fit has O(n log n) heap operations, independent of time magnitudes.'))
if __name__=='__main__':main()

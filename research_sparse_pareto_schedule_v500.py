"""Heap-ordered exact certificate construction on reachable DAG ideals only."""
import argparse,heapq
from pathlib import Path
from random import Random
from time import process_time
from experiment_queue import atomic
from research_release_precedence_v497 import masks,dp
from research_pareto_schedule_receipt_v498 import check,certificate

def generate(jobs,arcs):
    n=len(jobs);pre=masks(n,arcs)
    w=[0];incoming={0:[(0,0,-1,-1,-1)]};out={}
    while w:
        s=heapq.heappop(w)
        cc=sorted(incoming.pop(s))
        points=[];c0=None
        for t,c,u,j,k in cc:
            if c0 is None or c<c0:points.append((t,c,u,j,k));c0=c
        out[s]=points
        for i,(p,r,d,wt) in enumerate(jobs):
            if s>>i&1 or pre[i]&s!=pre[i]:continue
            q=s|(1<<i)
            assert q>s and q not in out
            if q not in incoming:
                heapq.heappush(w,q);incoming[q]=[]
            for j,(t,c,*_) in enumerate(points):
                ft=max(t,r)+p
                incoming[q].append((ft,c+wt*max(0,ft-d),s,j,i))
    return out

def instance(rng,n):
    return tuple((rng.randint(1,12),rng.randint(0,50),rng.randint(0,100),rng.randint(1,9)) for j in range(n))

def layer_arcs(n,k):
    return tuple((u,v) for start in range(0,n-k,k) for u in range(start,min(start+k,n)) for v in range(start+k,min(start+2*k,n)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    rng=Random(500);nodes=0;checked=0
    for _ in range(520):
        n=rng.randint(3,10);jobs=instance(rng,n)
        arcs=tuple((i,j) for i in range(n) for j in range(i+1,n) if rng.random()<.25)
        sparse=generate(jobs,arcs);dense=certificate(jobs,arcs)
        assert sparse==dense
        ok,z=check(jobs,arcs,sparse)
        assert ok and dp(jobs,arcs)[0][1]==z
        checked+=1;nodes+=len(sparse)
    scaled=[]
    for n,k in [(16,4),(48,4),(80,2)]:
        jobs=instance(rng,n);arcs=layer_arcs(n,k)
        t=process_time();state=generate(jobs,arcs);ms=(process_time()-t)*1000
        t=process_time();ok,z=check(jobs,arcs,state);check_ms=(process_time()-t)*1000
        assert ok and z is not None and len(state)==1+(n//k)*((1<<k)-1)
        if n<=16:
            t=process_time();dense=certificate(jobs,arcs);dense_ms=(process_time()-t)*1000
            assert dense==state
        else:dense_ms=None
        scaled.append(dict(jobs=n,width=k,exact_score=z,possible_subsets_if_unconstrained=str(1<<n),
             actual_reachable=len(state),sparse_cpu_ms=ms,proof_cpu_ms=check_ms,dense_cpu_ms_when_attempted=dense_ms))
    atomic(a.out,dict(route='sparse_reachable_pareto_complete',small_dense_comparisons=checked,small_reached_states=nodes,
        scaled=scaled,notes='Heap stores only reachable subset IDs. Numeric subset order makes each parent available before successors. Worst case still exponential on unconstrained cases. Large dense counterfactuals not executed.'))
if __name__=='__main__':main()

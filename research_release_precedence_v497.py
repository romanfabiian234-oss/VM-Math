"""Exact weighted tardiness with releases and precedence on a single machine."""
import argparse
from itertools import permutations
from pathlib import Path
from random import Random
from time import process_time
from experiment_queue import atomic

def masks(n,arcs):
    prereq=[0]*n
    for i,j in arcs:prereq[j]|=1<<i
    return prereq

def right_front(rows,single=False):
    ordered=sorted(rows)
    if not ordered:return []
    if single:return [min(rows,key=lambda r:(r[1],r[0],r[2]))]
    out=[];best=None
    for t,v,route in ordered:
        if best is not None and v>=best:continue
        out.append((t,v,route));best=v
    return out

def dp(jobs,arcs,single=False):
    n=len(jobs);top=(1<<n)-1;pre=masks(n,arcs);counts=1
    groups=[[] for _ in range(top+1)];groups[0].append((0,0,()))
    for state in range(top+1):
        frontier=right_front(groups[state],single)
        counts=max(counts,len(frontier));groups[state]=[]
        if state==top:return (min(frontier,key=lambda x:(x[1],x[0],x[2])) if frontier else None),counts
        for i,(p,r,d,w) in enumerate(jobs):
            if state>>i&1 or pre[i]&state!=pre[i]:continue
            old=groups[state|(1<<i)]
            for t,v,route in frontier:
                finish=max(t,r)+p
                old.append((finish,v+w*max(0,finish-d),(*route,i)))
    raise AssertionError('unreachable')

def score(jobs,arcs,route):
    if len(route)!=len(jobs) or set(route)!=set(range(len(jobs))):return None
    pos={i:r for r,i in enumerate(route)}
    if any(pos[i]>=pos[j] for i,j in arcs):return None
    t=z=0
    for idx in route:
        p,r,d,w=jobs[idx];t=max(t,r)+p;z+=w*max(0,t-d)
    return t,z

def brute(jobs,arcs):
    out=[]
    for route in permutations(range(len(jobs))):
        v=score(jobs,arcs,route)
        if v is not None:out.append((v[1],v[0],route))
    return min(out) if out else None

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    rng=Random(497);checked=0;miss=0;first=None;largest=0;cyclic=0
    for i in range(410):
        n=rng.randrange(3,8)
        job=tuple((rng.randrange(1,9),rng.randrange(0,16),rng.randrange(0,33),rng.randrange(1,10)) for j in range(n))
        arcs=[(i,j) for i in range(n) for j in range(i+1,n) if rng.random()<.12]
        if i%17==0: arcs.extend([(0,n-1),(n-1,0)])
        found,w=dp(job,arcs);old,_=dp(job,arcs,True);true=brute(job,arcs)
        if not true:assert found is None and old is None;cyclic+=1;continue
        assert found[1]==true[0] and found[0]==true[1] and score(job,arcs,found[2])==found[:2]
        checked+=1;largest=max(largest,w)
        if old[1]>found[1]:
            miss+=1
            if first is None:first=dict(jobs=job,arcs=arcs,exact=found,greedy_subset=old)
    assert miss>0
    medium=[]
    for n in (10,12,14):
        js=tuple((rng.randrange(1,12),rng.randrange(0,31),rng.randrange(0,90),rng.randrange(1,10)) for j in range(n))
        arcs=[(i,j) for i in range(n) for j in range(i+1,n) if rng.random()<.12]
        t=process_time();opt,w=dp(js,arcs);wall=(process_time()-t)*1000
        assert score(js,arcs,opt[2])==opt[:2]
        medium.append(dict(n=n,optimum=opt[1],max_frontier=w,cpu_ms=wall))
    atomic(a.out,dict(route='release_time_precedence_pareto_proof',direct_acyclic=checked,cyclic_rejected=cyclic,
      one_state_approach_suboptimal_cases=miss,first_simple_counterexample=first,max_small_pareto_frontier=largest,
      scaled_cases=medium,notes='Dominance is safe because earlier finish with no larger penalty can append any feasible suffix no later and no more expensively; no claim of natural-language parsing.'))
if __name__=='__main__':main()

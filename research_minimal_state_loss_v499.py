"""Minimize an exact counterexample to one-state subset compression."""
import argparse
from pathlib import Path
from itertools import product,permutations
from random import Random
from experiment_queue import atomic
from research_release_precedence_v497 import dp,brute,score

def fail(jobs):
    good,_=dp(jobs,[])
    poor,_=dp(jobs,[],True)
    return good,poor,poor[1]>good[1]

def simplify(jobs):
    current=tuple(jobs);n=len(current)
    count=0
    while True:
        change=False
        for i,j in product(range(n),range(4)):
            p,r,d,w=current[i];base=(1,0,0,1)[j]
            if current[i][j]<=base:continue
            mutated=[list(t) for t in current];mutated[i][j]-=1;mutated=tuple(map(tuple,mutated))
            if fail(mutated)[2]:current=mutated;change=True;count+=1
        if not change:return current,count

def prefix_trace(jobs,z):
    t=f=0;trace=[]
    for k in z:
        p,r,d,w=jobs[k];t=max(t,r)+p;f+=w*max(0,t-d)
        trace.append((t,f))
    return trace

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    rng=Random(499);two=0
    for _ in range(2300):
        js=tuple((rng.randint(1,8),rng.randint(0,13),rng.randint(0,21),rng.randint(1,5)) for j in range(2))
        assert not fail(js)[2]
        two+=1
    found=None
    for i in range(50000):
        js=tuple((rng.randint(1,5),rng.randint(0,7),rng.randint(0,12),rng.randint(1,4)) for j in range(3))
        if fail(js)[2]:found=js;break
    assert found
    jobs,moves=simplify(found);good,poor,status=fail(jobs)
    assert status and brute(jobs,[])[0]==good[1] and good[1]<poor[1]
    gg,pp=prefix_trace(jobs,good[2]),prefix_trace(jobs,poor[2])
    fork=None
    for k in range(1,len(jobs)):
        if set(good[2][:k])==set(poor[2][:k]) and gg[k-1][0]<pp[k-1][0] and gg[k-1][1]>pp[k-1][1]:
            fork=k;break
    assert fork==2,(jobs,gg,pp,good,poor)
    no_release=tuple((p,0,d,w) for p,r,d,w in jobs)
    assert not fail(no_release)[2]
    alts=[(route,score(jobs,[],route)[1]) for route in permutations(range(3))]
    atomic(a.out,dict(route='minimal_pareto_state_loss',minimum_jobs_for_this_failure=3,
      two_job_controls=two,source='authored algebraic counterexample; no ORQA reference or proprietary text',
      exact_optimum=good[1],lowest_accrued_cost_shortcut=poor[1],same_subset_prefix_fork=fork,
      minimal_coordinate_reductions=moves,prefixes=[gg,pp],artificial_fixture=jobs,all_order_costs=alts,
      proof='For two jobs every nonterminal subset contains at most one job and has a unique earliest feasible prefix. Compression can first lose a relevant finishing time in a two-job subset followed by a third job. Without release dates the prefix completion time is its duration sum, so one state suffices for this regular objective.'))
if __name__=='__main__':main()

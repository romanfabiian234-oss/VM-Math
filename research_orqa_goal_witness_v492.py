"""Independent symbolic and authored small witnesses for three frozen ORQA roots."""
import argparse
from functools import lru_cache
from itertools import product,permutations
from pathlib import Path
from random import Random
from experiment_queue import atomic

def procurement(a,b,demand):
    # Guard: enough containers from an item-producing source makes the finite search complete.
    cap=sum(demand)
    feasible=[(i,j) for i,j in product(range(cap+1),repeat=2)
              if all(i*q+j*t>=d for q,t,d in zip(a,b,demand))]
    scores={}
    for w in [(1,1),(1,2)]:
        v=min(i*w[0]+j*w[1] for i,j in feasible);scores[w]=v,sorted((i,j) for i,j in feasible if i*w[0]+j*w[1]==v)
    return scores

def objective(route, jobs, mode):
    t=0;loss=0
    for i in route:
        p,d,w=jobs[i];t+=p
        if mode=='weighted_late':loss+=w*max(0,t-d)
        elif mode=='absolute':loss+=abs(t-d)
        elif mode=='late':loss+=max(0,t-d)
        else:raise ValueError
    return loss

def sched(jobs):
    n=len(jobs);final=(1<<n)-1
    time=[sum(j[0] for i,j in enumerate(jobs) if mask>>i&1) for mask in range(1<<n)]
    @lru_cache(None)
    def plan(mask):
        if not mask:return 0,()
        opts=[]
        for i,(duration,due,w) in enumerate(jobs):
            if mask>>i&1:
                score,prior=plan(mask^(1<<i));opts.append((score+w*max(0,time[mask]-due),(*prior,i)))
        return min(opts)
    return plan(final)

def project(data,budgets,total):
    plan=[]
    for vals in product((0,1),repeat=len(data)):
        if sum(c*x for x,(g,c,v) in zip(vals,data))>total:continue
        if any(sum(c*x for x,(g,c,v) in zip(vals,data) if g==k)>u for k,u in enumerate(budgets)):continue
        plan.append(vals)
    f=lambda xs,mode:sum((c if mode=='spend' else v)*x for x,(_,c,v) in zip(xs,data))
    n=max(f(p,'value') for p in plan);s=max(f(p,'spend') for p in plan)
    return (n,[p for p in plan if f(p,'value')==n]),(s,[p for p in plan if f(p,'spend')==s])

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    fruit=procurement((2,2,2),(3,3,3),(6,6,6))
    assert fruit[(1,1)]==(2,[(0,2)]) and fruit[(1,2)]==(3,[(3,0)])
    # A plausible feasible route may look good under a changed objective but not its literal criterion.
    projects=((0,4,9),(0,5,2),(1,3,6),(1,5,2))
    n,b=project(projects,(5,5),10)
    assert n==(15,[(1,0,1,0)]) and b==(10,[(0,1,0,1)])
    assert projects[0][1]<=5 and projects[1][1]<=5 and sum(p[1] for p in projects[:2])>5
    random=Random(492);controls=0;cases=0;first=None
    for _ in range(330):
        n=random.randrange(3,7)
        jobs=tuple((random.randrange(1,7),random.randrange(0,23),random.randrange(1,7)) for j in range(n))
        allp=list(permutations(range(n)))
        s0=min((objective(route,jobs,'weighted_late'),route) for route in allp)
        assert sched(jobs)==s0
        controls+=len(allp)
        wa={rt for rt in allp if objective(rt,jobs,'weighted_late')==s0[0]}
        ua=min(objective(rt,jobs,'absolute') for rt in allp)
        aa={rt for rt in allp if objective(rt,jobs,'absolute')==ua}
        if not wa&aa:
            cases+=1
            if not first:first=(jobs,s0,(ua,min(aa)))
    assert cases and first
    atomic(a.out,dict(route='same_context_independent_goal_certificates',
      root_147={'count_optimum':fruit[(1,1)],'weighted_distance_optimum':fruit[(1,2)],'criterion_branch':'count versus distance distinguishable'},
      root_48={'npv_not_cost_optimum':project(projects,(5,5),10)[0],'max_spend_separate':b,
               'per_project_cap_does_not_imply_sector_cap':True},
      root_94={'weighted_late_vs_abs_paraphrase':first,'control_families':330,'orders_checked':controls,'disjoint_optima':cases},
      notes='Human source grouped semantic readings held; numeric instances are our own exact counterexamples, not values supplied by ORQA. Author reference indices not accessed by this experiment.'))
if __name__=='__main__':main()

"""Check globally coupled and disconnected systems separately; retain slow cases."""
from collections import Counter
from fractions import Fraction as Q
import json
from random import Random
import resource
from time import perf_counter
from factored_noise import factored
from measured_range import Observation
from noise_feasible import project_goal,check_projected


def build(seed,components,cross):
    rng=Random(seed)
    n=components*2
    obs=[]
    goal={}
    for i in range(components):
        x,y=i*2,i*2+1
        a,b=Q(rng.randrange(8,31),3),Q(rng.randrange(-8,9),4)
        obs.extend((Observation({x:1},a,1),Observation({y:1},b,2),
                    Observation({x:1,y:1},a+b,1),Observation({x:2,y:-1},2*a-b,Q(1,2))))
        goal[x]=(-1 if i%2 else 1)
    if cross:
        obs.append(Observation({0:1,n-1:1},obs[0].reading+obs[-3].reading,2))
    if seed%13==0:
        obs.append(Observation({n-1:1},120,1))
    return n,obs,goal


def run():
    results={}
    for c,h,reps in ((1,False,24),(2,True,24),(4,False,12),(7,False,4)):
        times,flags=Counter(),Counter()
        for seed in range(7267,7267+reps):
            n,obs,q=build(seed,c,h)
            t=perf_counter()
            a=factored(n,(),obs,q,cap=3000)
            times["factored"]+=perf_counter()-t
            t=perf_counter()
            b=project_goal(n,(),obs,q,cap=3000)
            times["monolithic"]+=perf_counter()-t
            flags["factored_"+a.status]+=1
            flags["monolithic_"+b.status]+=1
            flags["factored_elimination_pairs"]+=a.visits
            flags["monolithic_elimination_pairs"]+=b.visits
            if b.status!="resource_bound":
                assert check_projected(n,(),obs,q,b)
                assert a.status==("range" if b.status=="projected" else "inconsistent")
                assert (a.low,a.high)==(b.lower,b.upper)
        results[f"{c}-{'coupled' if h else 'separable'}"]={"counts":flags,"timings_s":times}
    return {"panels":results,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

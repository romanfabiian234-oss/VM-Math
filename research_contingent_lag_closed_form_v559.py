"""Closed form for one relative time window and one uncertain observed clock."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
from random import Random
from experiment_queue import atomic
from research_single_action_greedy_policy_v557 import greedy
from research_observation_quantifier_schedule_v555 import compatibility

def bound(a,b,r,D,l,u,d,same_tick=True):
    assert 0<=a<=b and 0<=r<=D and l<=u and d>=0
    weak=a+u>=r and b+l<=D
    strong=max(r,b+l)<=min(D,a+u)
    if same_tick:observe_while_legal=d<=u
    else:observe_while_legal=d<u
    return weak,strong,weak and (strong or observe_while_legal)

def schedule(c,a,b,r,D,l,u,d,same_tick=True):
    weak,strong,dynamic=bound(a,b,r,D,l,u,d,same_tick)
    if not dynamic:return None
    if strong:return max(r,b+l)
    signal=c+d
    if same_tick:return min(D,max(r,c+l,signal))
    if signal<D:
        return max(r,c+l,(signal+min(D,c+u))/2)
    return D

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    R=Random(559);C=Counter()
    for i in range(1750):
        s=sorted(R.sample(range(1,15),R.randint(2,6)))
        a,b=s[0],s[-1];r=R.randint(0,8);deadline=R.randint(r,18)
        l=R.randint(-5,5);u=R.randint(l,7);delay=R.randint(0,8)
        allowed=[{(t,) for t in range(r,deadline+1) if l<=t-c<=u} for c in s]
        O=[(t,) for t in s]
        W,S,A=bound(a,b,r,deadline,l,u,delay)
        assert W==all(allowed) and S==bool(set.intersection(*allowed))
        assert A==(greedy(O,deadline,allowed,delay)[0] is not None)==compatibility(O,allowed,delay)
        # On a discrete tick, require that an observation precede the action by
        # at least 1. This is stricter than same-tick and a separate dense model.
        strict_grid=bound(a,b,r,deadline,l,u,delay+1)[2]
        assert strict_grid==(greedy(O,deadline,allowed,delay+1)[0] is not None)
        if A:
            assert all((schedule(c,a,b,r,deadline,l,u,delay),) in v for c,v in zip(s,allowed))
        # Dense-time constructive schedule admits fractional actions.
        dense=bound(Q(a),Q(b),Q(r),Q(deadline),Q(l),Q(u),Q(delay),False)[2]
        if dense:
            for c in [Q(s[0]),Q(s[-1]),Q(s[0]+s[-1],2)]:
                t=schedule(c,Q(a),Q(b),Q(r),Q(deadline),Q(l),Q(u),Q(delay),False)
                assert r<=t<=deadline and l<=t-c<=u
        C['discrete_controls']+=1;C['weak']+=W;C['strong']+=S
        C['dynamic']+=A;C['zero_tick_boundary_changes_result']+=A and not strict_grid
    atomic(args.out,dict(route='single_contingent_window_closed_form',counts=C,
      result='Weak iff both extreme worlds can choose some legal time. Strong iff the intersection of all action windows and the global release/deadline is nonempty. Dynamics adds the option of responding when the signal delay does not exceed the allowed relative upper limit (strictly less when the signal must have happened first in dense time). With a deadline, wait/respond when observed or use the deadline itself before a late signal. If all individually legal acts must precede visibility, each feasible policy can only make a fixed choice. Exact proof assumes no informative second signals, all choices share the same relative window, and no effect on arrivals.'))
if __name__=='__main__':main()

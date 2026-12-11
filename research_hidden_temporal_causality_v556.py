"""Independent exact reproduction of a published observability counterexample."""
import argparse,itertools
from pathlib import Path
from experiment_queue import atomic
from research_observation_quantifier_schedule_v555 import policy_search,compatibility

# Abstract one-time action M and observation signals C, G1, G2 from AAAI 2007
# Figure 1/2. The script models mathematical constraints, no real-world advice.
def check(step):
    h=240//step
    def span(a,b):
        assert a%step==0 and b%step==0
        return range(a//step,b//step+1)
    independent=[(g1,g2) for g1 in span(60,150) for g2 in span(150,240)]
    full=[(c,c+u,c+v) for c in span(30,60) for u in span(30,90) for v in span(120,180)]
    hidden=[(g1,g2) for c,g1,g2 in full]
    def legal(world):
        t=world[-1];return {(m,) for m in range(h+1) if 60<=step*(t-m)<=120}
    results={}
    for name,W,O in [('independent',independent,independent),('shared_visible',full,full),('shared_hidden',full,hidden)]:
        D=[legal(w) for w in W];lags=[0,60//step,60//step+1]
        flags=[policy_search(O,h,1,D,l) for l in lags]
        assert flags==[compatibility(O,D,l) for l in lags]
        strong=bool(set.intersection(*D));weak=all(D)
        results[name]=dict(worlds=len(W),weak=weak,strong=strong,
                           dynamic_at_delays={l*step:d for l,d in zip(lags,flags)})
        assert weak and not strong
        assert flags==([True,True,False] if name=='shared_visible' else [False,False,False])
        if name=='shared_visible':
            assert all((c+60//step,) in d for (c,u,v),d in zip(W,D))
    return results
def analytic():
    # The extremal continuous counterworlds prescribe disjoint action windows
    # while sharing the observation history through the earlier deadline.
    P=(30,120,150);Q=(60,120,240)
    for c,u,v in (P,Q):assert 30<=c<=60 and 30<=u-c<=90 and 120<=v-c<=180
    I=lambda w:(w[2]-120,w[2]-60)
    assert I(P)==(30,90) and I(Q)==(120,180)
    assert min(P[1:]+Q[1:])>I(P)[1]
    # Delay beyond 60 hides C itself at t=90 in both worlds.
    for l in (61,99):assert min(P[0]+l,Q[0]+l)>I(P)[1]
    # At C+60, every continuous second-arrival offset in [120,180]
    # has its required lead in [60,120], by interval translation.
    assert (120-60,180-60)==(60,120)
    return dict(disjoint_action_intervals=[I(P),I(Q)],common_no_observation_through=90,
         visible_shared_strategy_offset=60,maximum_visibility_delay_if_same_tick_allowed=60)
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    out={step:check(step) for step in (30,15)}
    atomic(a.out,dict(route='published_observability_counterexample',finite=out,continuous_certificate=analytic(),
       source='Michael D. Moffitt, On the Partial Observability of Temporal Uncertainty, AAAI 2007 Figures 1–2.',
       limits='Finite controls checked by two algorithms; separate analytic witness and policy apply to the continuous illustrated case. Visibility delay test beyond the original examples is our extension. Abstract temporal decisions only.'))
if __name__=='__main__':main()

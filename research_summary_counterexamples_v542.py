"""Countermodel pairs for educational scheduling summary questions."""
import argparse
from pathlib import Path
from experiment_queue import atomic
from research_expert_schedule_goal_scope_v541 import basics,priority,jumping_events,timegrid

# Exercises #29–36, Lippman §7.5. W=work, P=critical path, H=claimed makespan.
SUMMARIES={
 29:(2,None,30,30),30:(2,40,None,15),31:(2,100,40,50),32:(2,50,None,40),
 33:(3,None,30,20),34:(3,60,None,20),35:(2,None,25,30),36:(2,20,None,25)}
# Own constructions. Each triple is durations, static priority, intentional shift.
CASES={
 29:[([30,5],None,0)],31:[([40,25,25,10],None,0)],
 32:[([40,10],None,0),([30,10,10],[1,2,0],0)],
 34:[([20,20,20],None,0)],
 35:[([25,15,15],None,0),([25,5,5],[1,2,0],0)],
 36:[([10,10],None,15)],
}
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    res={}
    for i,(k,W,P,H) in SUMMARIES.items():
        if (W is not None and W>k*H) or (P is not None and P>H):
            assert i not in CASES
            res[i]=dict(arbitrary='infeasible',non_delay='infeasible',reason='workload' if W is not None and W>k*H else 'path');continue
        checks=[]
        for d,order,shift in CASES[i]:
            pred=[[] for _ in d]
            assert W is None or sum(d)==W
            assert P is None or basics(d,pred)[-1]==P
            if order is None:order=list(range(len(d)))
            T,_=priority(d,pred,k,order)
            assert T+shift==H
            opt,_=jumping_events(d,pred,k);assert timegrid(d,pred,k,opt) is not None and timegrid(d,pred,k,opt-1) is None
            checks.append(dict(optimum=opt,makespan=H,gratuitous_idle_inserted=bool(shift)))
        if H in (P,):
            kind='guaranteed_optimal'
        elif W==k*H:
            kind='guaranteed_optimal'
        elif W is not None and W<H:
            kind='never_optimal'
        else:
            assert {c['optimum']==H for c in checks}=={False,True}
            kind='not_determined_by_summary'
        assert all(c['optimum']==H for c in checks) if kind=='guaranteed_optimal' else True
        assert all(c['optimum']<H for c in checks) if kind=='never_optimal' else True
        res[i]=dict(arbitrary=kind,non_delay=('infeasible' if H>W else kind) if W is not None else kind,
         witnesses=checks)
    atomic(a.out,dict(route='summary_scope_countermodels',results=res,
      logic='CP and W/k lower bound; positive durations and unlimited waiting permit idle shifts. Serial schedule always feasible for identical processors and no releases. Any non-delay schedule has at least one active processor before completion so makespan <= work. Synthetic witness durations independent of source prose.'))
if __name__=='__main__':main()

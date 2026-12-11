"""Split global/hazard-regime selective risk on private V507 prediction arrays."""
import argparse,json
from fractions import Fraction
from pathlib import Path
from random import Random
import torch
from experiment_queue import atomic
from research_finite_pool_selectors_v507 import upper_count

def summarize(g,mask,cal,bad,bound):
    z=mask&g&~cal;n=int(z.sum());e=int((z&bad).sum())
    return dict(selected=n,wrong=e,test_n=int((g&~cal).sum()),bound=None if bound is None else float(bound),
       covers=None if bound is None or not n else Fraction(e,n)<=bound)

def best(regime,conf,cal,bad,mult):
    vals=conf[regime].sort().values
    if not len(vals):return torch.zeros_like(regime),None,None
    grid=sorted({float(vals[int(q*(len(vals)-1))]) for q in (0,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95)})
    best=None
    for t in grid:
        z=regime&(conf>t);N=int(z.sum());n=int((z&cal).sum());e=int((z&cal&bad).sum());h=N-n
        if h==0:continue
        B=Fraction(upper_count(N,n,e,mult)-e,h)
        if B<=Fraction(1,20) and (best is None or h>best[0]):best=(h,B,z,t)
    if best is None:return torch.zeros_like(regime),None,None
    return best[2],best[1],best[3]

def process(data):
    p,truth,c,d,m,y=data
    cnf=m.abs();tie=(y==1);bad=torch.where(m<0,0,2)!=y
    idx=list(range(len(y)));Random(12389).shuffle(idx);cal=torch.zeros(len(y),dtype=torch.bool);cal[idx[:len(y)//3]]=True
    dur,rel,due=(c[:,0]*8,c[:,1]*16,c[:,2]*24)
    late1=(torch.maximum(p[:,0].clamp_min(0),rel)+dur>due).long()
    late2=(torch.maximum(p[:,2].clamp_min(0),rel)+dur>due).long()
    key=late1+late2
    any0=torch.ones(len(y),dtype=torch.bool)
    # 12 thresholds for each of global plus three groups, no adaptively fitted strata.
    mlt=20*48
    zg,bg,tg=best(any0,cnf,cal,bad,mlt)
    out={'global':summarize(any0,zg,cal,bad,bg)|{'threshold':tg},'groups':{}}
    union=torch.zeros_like(zg)
    for v in range(3):
        g=key==v;w,q,t=best(g,cnf,cal,bad,mlt);union|=w
        out['groups'][str(v)]={'global_slice_not_guaranteed':summarize(g,zg,cal,bad,None),
            'regime_selected':summarize(g,w,cal,bad,q)|{'threshold':t},
            'full_test_ties':int((g&~cal&tie).sum())}
    out['all_regime_choices']=summarize(any0,union,cal,bad,Fraction(1,20))
    # If no predictions are selected, the bound isn't a claim of nonzero coverage.
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    torch.set_num_threads(a.threads);tr={}
    for seed in (37,83):
        d=torch.load(a.dir/f'v507-seed{seed}.pt',weights_only=True,map_location='cpu')['private_numeric_fixture_predictions']
        tr[str(seed)]={k:process(v) for k,v in d.items()}
    atomic(a.out,dict(route='finite_pool_predictable_regime_bound',outcomes=tr,
      notes='Existing V507 finite numeric pools, not a new transfer experiment. The three exogenous observable strata use only inferred finish and known release/deadline. Simultaneous bound valid within this fixed grid if specified before inspecting subgroup outcomes; exploratory reuse bars a confirmatory claim. Global bound is not a subgroup bound.'))
if __name__=='__main__':main()

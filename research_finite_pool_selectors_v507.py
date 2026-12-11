"""Finite-population bound for the error rate among nonabstained fixture predictions."""
import argparse
from fractions import Fraction
from math import comb
from pathlib import Path
from random import Random
from time import monotonic
import torch
from torch.nn import functional as F
from experiment_queue import atomic
from research_calibrated_suffix_v506 import run
from research_typed_suffix_decoder_v502 import Encoder
from research_latent_frontier_continuation_v501 import make,labelled,tensors

def numerator(N,K,n,e):
    lo=max(0,n-(N-K));hi=min(K,n,e)
    if hi<lo:return 0
    value=comb(K,lo)*comb(N-K,n-lo);total=value
    for i in range(lo,hi):
        v=value*(K-i)*(n-i);d=(i+1)*(N-K-n+i+1)
        value,rem=divmod(v,d);assert not rem
        total+=value
    return total

def upper_count(N,n,e,denom):
    """largest K with P(Hypergeom(N,K,n)<=e) >= 1/denom."""
    assert 0<=e<=n<=N and denom>0
    base=comb(N,n);lo=e;hi=N-n+e
    while lo<hi:
        k=(lo+hi+1)//2
        if numerator(N,k,n,e)*denom>=base:lo=k
        else:hi=k-1
    return lo

def audit_math():
    checks=0
    for N in range(2,13):
        for m in range(1,N+1):
            z=comb(N,m)
            for K in range(N+1):
                fail=sum(comb(K,e)*comb(N-K,m-e) for e in range(max(0,m-N+K),min(m,K)+1)
                         if K>upper_count(N,m,e,20))
                assert 20*fail<=z
                checks+=1
    return checks

def fresh(seed,mode,N,used):
    rng=Random(seed);out=[]
    while len(out)<N:
        def job():
            if mode=='wide':return rng.randint(8,14),rng.randint(14,32),rng.randint(22,50),rng.randint(5,12)
            return rng.randint(1,7),rng.randint(0,13),rng.randint(0,24),rng.randint(1,6)
        js=(job(),job(),job());key=(tuple(sorted(js[:2])),js[2])
        if key in used:continue
        used.add(key);y,a,b,r=labelled(js)
        f=[[v/s for v,s in zip(j,(8,16,24,8))] for j in js]
        out.append((f,y,[a[0]/24,a[1]/160],[b[0]/24,b[1]/160],r))
    return tensors(out)

def split(pred,seed):
    _,_,_,_,m,y=pred
    # Threshold grid is computed only from unlabeled scores of the fixed finite pool.
    z=m.abs().sort().values
    thresholds=sorted({float(z[int(q*(len(z)-1))]) for q in (0,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95)})
    perm=list(range(len(y)));Random(seed).shuffle(perm)
    c=torch.zeros(len(y),dtype=torch.bool);c[perm[:len(y)//3]]=True
    wrong=torch.where(m<0,0,2)!=y
    al=20*len(thresholds); rows=[]
    for t in thresholds:
        chosen=m.abs()>t
        k=int(chosen.sum());n=int((c&chosen).sum());e=int((c&chosen&wrong).sum());h=k-n
        if not h:continue
        bound=Fraction(upper_count(k,n,e,al)-e,h)
        rows.append((t,n,e,h,bound,chosen))
    candidates=[r for r in rows if r[4]<=Fraction(1,20)]
    if not candidates:return dict(grids=len(thresholds),selected=None),m,wrong,c
    t,n,e,h,u,ch=max(candidates,key=lambda r:r[3])
    # Held outcomes read after the chosen threshold and simultaneous bound are fixed.
    err=int((~c&ch&wrong).sum())
    return dict(grids=len(thresholds),selected=dict(threshold=t,cal_n=n,cal_wrong=e,test_n=h,test_wrong=err,
       bound=float(u),covered_by_bound=Fraction(err,h)<=u),unconditional_test_n=int((~c).sum())),m,wrong,c

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed);g=torch.Generator().manual_seed(a.seed+91)
    used=set()
    for seed,mode,k,rev in ((111,'in',2400,False),(192,'in',900,False),(293,'goals',900,False),(394,'wide',900,False),(495,'in',420,True),
        (813,'in',2300,False),(922,'in',500,False),(1031,'in',700,False),(1148,'in',1050,False),(1251,'wide',700,False),(1362,'wide',1050,False)):
        make(seed,mode,k,used,rev)
    X,Y,A,B,R=tensors(make(2071,'in',2450,used))
    panels={k:fresh(s,k,5400,used) for k,s in [('in',3165),('wide',4293)]}
    net=Encoder();opt=torch.optim.AdamW(net.parameters(),lr=.002);t=monotonic()
    for i in range(2000):
        j=torch.randint(0,len(X),(64,),generator=g);u,v=net(X[j]);opt.zero_grad(set_to_none=True)
        loss=F.mse_loss(u,A[j])+F.mse_loss(v,B[j]);loss.backward();opt.step()
    net.eval()
    pd={k:run(net,x) for k,x in panels.items()}
    config={k:split(pd[k],12389) for k in panels};route={k:x[0] for k,x in config.items()}
    if route['in']['selected']:
        t0=route['in']['selected']['threshold'];_,m,e,c=config['wide']
        optset=(m.abs()>t0)&~c
        route['unchecked_source_threshold_on_wide']=dict(n=int(optset.sum()),wrong=int((optset&e).sum()),validated=False)
    raw=a.out.with_suffix('.pt');tmp=raw.with_suffix('.tmp');torch.save({'private_numeric_fixture_predictions':pd},tmp);tmp.replace(raw)
    atomic(a.out,dict(route='finite_pool_simultaneous_selective_bound',seed=a.seed,train=len(X),steps=2000,
      combinatorial_bound_checks=audit_math(),panels=route,elapsed_s=monotonic()-t,
      notes='For each threshold conditional on selected sample size, calibration is simple uniform sampling without replacement from the fixed selected subpool. Exact hypergeometric tail inversion and Bonferroni control bound realized errors in the remaining finite pool, not future arbitrary samples. Labels from exact synthetic fixtures. The moved threshold has no coverage guarantee.'))
if __name__=='__main__':main()

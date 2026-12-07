"""Check relevance gate transitions and a conservative continuous-state band."""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np

from learned_slice import panels,predict,reference,rollout,sigmoid,table,truth


def modes(w):
    yield 'float32',tuple(np.asarray(x,dtype=np.float32) for x in w)
    yield 'float16',tuple(np.asarray(x,dtype=np.float16).astype(np.float32) for x in w)
    for bits in (8,4):
        maxv=(1<<(bits-1))-1
        buf=[]
        for item in w:
            delta=max(float(np.max(np.abs(item)))/maxv,1e-15)
            codes=np.clip(np.rint(item.astype(np.float64)/delta),-maxv,maxv)
            buf.append((codes*delta).astype(np.float32))
        yield f'int{bits}_sim',tuple(buf)


def continuous_band(w,epsilon,post=lambda x:x):
    # Check an interval enclosure, not merely corners of a nonlinear function.
    # Numerical slack is deliberately wider than ordinary Float64 rounding;
    # this is an environmental numerical certificate, not a proof of libm.
    a,b,c,d=(np.asarray(v,dtype=np.float64) for v in w)
    outputs=[]
    for r in table():
        target=truth(*map(bool,r))
        lo=np.where(r==1,1-epsilon,0.).astype(np.float64)
        hi=np.where(r==1,1.,epsilon).astype(np.float64)
        lo[2:]=r[2:]
        hi[2:]=r[2:]
        if r[2]==1:
            # A destination's prior relevance and selected destination value
            # are the same scalar and cannot drift independently.
            mat=np.stack((a[0]+a[1],a[2],a[3]))
            lo=lo[[0,2,3]]
            hi=hi[[0,2,3]]
        else:
            mat=a
        p=np.maximum(mat,0)
        n=np.minimum(mat,0)
        l=np.tanh(lo@p+hi@n+b)
        h=np.tanh(hi@p+lo@n+b)
        m=np.maximum(c,0)
        k=np.minimum(c,0)
        lower=float(post(float(sigmoid(l@m+h@k+d))))-1e-7
        upper=float(post(float(sigmoid(h@m+l@k+d))))+1e-7
        outputs.append(lower-(1-epsilon) if target else epsilon-upper)
    return min(outputs)


def run(weights,out):
    t,cpu=perf_counter(),process_time()
    report={}
    test=list(panels(5413931,23,750,18,'minimal'))
    target=np.array([truth(*map(bool,r)) for r in table()])
    with np.load(weights,allow_pickle=False) as ck:
        for seed in (7,23,47):
            w=tuple(ck[f's{seed}_full_{j}'] for j in range(4))
            results={}
            for mode,qw in modes(w):
                step_output=predict(table(),qw)
                signs=(step_output>=.5)
                step=int(np.count_nonzero(signs==target))
                raw=project=0
                for n,seq,k in test:
                    ref=reference(n,seq,k)
                    raw+=rollout(qw,n,seq,k)==ref
                    project+=rollout(qw,n,seq,k,project=True)==ref
                interval={str(x):continuous_band(qw,x) for x in (.025,.05,.10,.20)}
                results[mode]=dict(one_step=step,total_steps=len(target),raw_exact=raw,
                                   projected_exact=project,episodes=len(test),
                                   min_step_margin=float(np.min(np.abs(step_output-.5))),
                                   interval_slack=interval,
                                   simulated=mode.startswith('int'))
            report[str(seed)]=results
    data=dict(modes=report,wall_s=perf_counter()-t,cpu_s=process_time()-cpu,
              peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(a.weights,a.out)

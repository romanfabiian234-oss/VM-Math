"""Compare exact single/whole state bit masks and learned array recurrence."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import resource
from statistics import median
from time import perf_counter,process_time

import numpy as np

from learned_slice import reference,rollout
from slice_bits import as_set,backward,compile_program,forward


def small(seed):
    r=random.Random(seed)
    for _ in range(160):
        n=r.randrange(3,36)
        m=r.randint(0,75)
        moves=tuple((r.randrange(n),r.sample(range(n),r.randrange(4))) for _ in range(m))
        yield n,moves,r.randrange(n)


def sample(seed,n,m,shape):
    r=random.Random(seed)
    p=1 if shape=='sparse' else 5
    return tuple((r.randrange(n),tuple(r.sample(range(n),r.randrange(p+1)))) for _ in range(m))


def timed(fn,num):
    t=[]
    out=None
    for _ in range(num):
        s=perf_counter()
        out=fn()
        t.append(perf_counter()-s)
    return out,median(t)


def run(weights,out):
    started,cpu=perf_counter(),process_time()
    small_check=Counter(cases=0,correct=0)
    for n,s,q in small(4199389):
        c=compile_program(n,s)
        a=as_set(backward(c,n,q))
        b=as_set(forward(c,n)[q])
        small_check['cases']+=1
        small_check['correct']+=a==b==reference(n,s,q)
    trials=[]
    with np.load(weights,allow_pickle=False) as f:
        w=tuple(f[f's7_full_{i}'] for i in range(4))
    for j,(n,m,shape) in enumerate(((64,500,'sparse'),(64,500,'dense'),
                                    (160,1800,'sparse'),(160,1800,'dense'),
                                    (512,3000,'sparse'),(512,3000,'dense'))):
        s=sample(690811+j*941,n,m,shape)
        c,t_compile=timed(lambda:compile_program(n,s),7)
        q=n//3
        fwd,t_fwd=timed(lambda:forward(c,n),7)
        back,t_back=timed(lambda:backward(c,n,q),7)
        qset,t_neural=timed(lambda:rollout(w,n,s,q,project=True),3)
        visits,t_batch=timed(lambda:tuple(backward(c,n,j) for j in range(n)),3)
        # Explicit independent sets for every query are derived in one forward pass.
        want=[{j} for j in range(n)]
        for dst,refs in s:
            want[dst]=set().union(*(want[i] for i in refs))
        exact=fwd==visits and all(as_set(a)==b for a,b in zip(fwd,want)) and as_set(back)==qset==want[q]
        trials.append(dict(width=n,steps=m,shape=shape,exact=exact,preprocess_s=t_compile,
                           single_back_s=t_back,single_neural_s=t_neural,full_forward_s=t_fwd,
                           repeated_backward_s=t_batch,nominal_dual_head_bits=n*n))
    r=dict(smoke=small_check,scale=trials,cpu_s=process_time()-cpu,wall_s=perf_counter()-started,
           peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    assert small_check['cases']==small_check['correct'] and all(z['exact'] for z in trials)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(a.weights,a.out)

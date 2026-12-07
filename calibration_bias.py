"""Finite Bayesian calibration accounting for sensor-specific bias."""
import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
from fractions import Fraction as Q
import resource
from time import perf_counter,process_time

from sensor_calibration import bayes,examples,score

STATES=tuple(product((-1,1),repeat=2))


def law(p,q,rho=0.,sign=1):
    return tuple((p if a==1 else 1-p)*((1-rho)*(q if b==1 else 1-q)+rho*(b==sign*a))
                 for a,b in STATES)


def compact(table,counts):
    x=0.
    for prob,n in zip(table,counts,strict=True):
        if n and prob==0:
            return -math.inf
        if n:
            x+=n*math.log(prob)
    return x


def log_mix(values):
    vals=tuple(values)
    top=max(vals)
    if top==-math.inf:
        return top
    return top+math.log(sum(math.exp(z-top) for z in vals))-math.log(len(vals))


def model(bias,strength,signs=(-1,1)):
    base=tuple(law(p,q) for p,q in bias)
    alternative=tuple(law(p,q,r,s) for (p,q),r,s in product(bias,strength,signs))
    return base,alternative


def posterior(pairs,model):
    found=Counter(pairs)
    counts=tuple(found[z] for z in STATES)
    base,shared=model
    a=log_mix(compact(x,counts) for x in base)
    b=log_mix(compact(x,counts) for x in shared)
    z=max(a,b)
    if z==-math.inf:
        raise ValueError('all hypotheses imply impossible evidence')
    a,b=math.exp(a-z),math.exp(b-z)
    return b/(a+b)


def run(out):
    t,cpu=perf_counter(),process_time()
    outp={}
    definitions=(('unbiased',Q(2,3),'both',False),('biased_positive',Q(2,3),'positive',True),
                 ('biased_negative',Q(2,3),'negative',True),('biased_weak',Q(1,4),'positive',True))
    fit_nuisance=model(tuple(product((.25,.50,.70,.85),repeat=2)),(.25,.45,2/3,.82))
    for i,(name,rho,orig,bias) in enumerate(definitions):
        z=list(examples(915814+i*815,320,24,rho,orig,bias))
        exact=model(((.85,.85) if bias else (.5,.5),),(float(rho),),
                    (1,) if orig=='positive' else (-1,) if orig=='negative' else (-1,1))
        outp[name]=dict(symmetric_assumed=score(z,lambda p:bayes(p,rho)),
                        finite_nuisance_models=score(z,lambda p:posterior(p,fit_nuisance)),
                        known_law_control=score(z,lambda p:posterior(p,exact)))
    data=dict(panels=outp,cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
              peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(a.out)

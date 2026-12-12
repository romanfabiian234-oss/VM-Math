"""Opt-in abstention when *different* signed integer functions are too close.
A stability check is not proof that a language problem has been interpreted well.

Assume each member's logits have maximum absolute uncertainty eps. In exact
arithmetic, each softmax numerator and normalizer changes by at most exp(eps)
multiplicatively, so each path probability is within exp(2*eps). Addition of
nonnegative terms and maxima preserve this factor. Hence a strict ratio above
exp(4*eps) protects the winning class against another class. A tiny positive
floating guard is heuristic, not certified floating-point interval arithmetic.
The proof assumes the same typed slots, implicit atom and allowed paths.
"""
import math
import numpy as np
import d12a_projection_runtime as runtime

def decide(ns,z,domain='integer',pooling='path',*,eps=0.0):
    if type(eps) not in (int,float)or not 0<=eps<=1 or not math.isfinite(eps):
        raise ValueError('eps must be a finite scalar in [0,1]')
    p,y=runtime.decode(ns,z,domain,pooling)
    values,ok=runtime.execute_all(ns)
    if domain=='nonnegative_final':ok&=values>=0
    _,labels=runtime._index(len(ns))
    x=np.where(ok[None,:],np.asarray(z,dtype=np.float64),-np.inf)
    with np.errstate(over='ignore',under='ignore'):
        w=np.exp(x-x.max(1,keepdims=True))
    path=(w/w.sum(1,keepdims=True)).mean(0)
    cls=int(labels[runtime.core.lattice(len(ns)).index(p)])
    scores=np.zeros(int(labels.max())+1,dtype=np.float64)
    if pooling=='function':np.add.at(scores,labels,path)
    else:np.maximum.at(scores,labels,path)
    best=float(scores[cls]);scores[cls]=0.;second=float(scores.max())
    if best-second<=1.e-12 or (second and best<=second*math.exp(4*eps)+1.e-12):
        return dict(status='abstain',reason='distinct function scores unresolved')
    return dict(status='research_candidate',plan=p,checked_integer_answer=y)

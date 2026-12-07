"""Numerical proposals for sparse proof support, followed by exact checking."""
import numpy as np
from algebra_support import matrix,choose


def minimum_norm(case,k,iterations=0):
    a,g=matrix(case)
    norm=np.linalg.norm(a,axis=1)
    a=(a/np.maximum(norm,1e-200)[:,None]).T
    scale=np.ones(a.shape[1])
    for i in range(iterations+1):
        c=np.linalg.lstsq(a*scale[None,:],g,rcond=1e-12)[0]*scale
        if i<iterations:
            scale=np.sqrt(np.maximum(np.abs(c),1e-12))
    return choose(np.abs(c),k)


def pursuit(case,k):
    a,g=matrix(case)
    norm=np.linalg.norm(a,axis=1)
    a=(a/np.maximum(norm,1e-200)[:,None]).T
    rest=g
    selected=[]
    for _ in range(min(k,a.shape[1])):
        p=np.abs(a.T @ rest)
        p[selected]=-1
        which=int(np.argmax(p))
        selected.append(which)
        m=a[:,selected]
        coeff=np.linalg.lstsq(m,g,rcond=1e-12)[0]
        rest=g-m@coeff
    return tuple(selected)

"""Shared scratch axis scorer. It can choose only the next valid split."""
from math import log1p
import numpy as np
from box2d import half_matrix,low,seek
from box2d_probe import case


def vector(box,b):
    t=np.array(b,float)
    total=float(np.ptp(t))
    rel=(t-t.min())/max(total,1e-80)
    width=[float(hi-lo) for lo,hi in box]
    package=[]
    for i in range(2):
        orient=rel if i==0 else rel.T
        scatter=np.abs(np.diff(orient,axis=0)).ravel()
        near=np.min(orient,axis=1)
        slope=np.diff(near)
        package.append([1,width[i]/sum(width),log1p(len(orient)),
                        float(scatter.max()) if len(scatter) else 0.,
                        float(scatter.mean()) if len(scatter) else 0.,
                        float(near.max()-near.min()),float(np.mean(np.abs(slope))) if len(slope) else 0.,
                        float((near<.2).mean()),float(orient.min(axis=0).mean())])
    return np.asarray(package)


def training():
    v,y=[],[]
    def gather(box,b):
        if b is None:
            return
        base=low(b)
        spread=max(max(p) for p in b)-base
        if not spread:
            return
        ci=np.array([float((min(low(t) for t in half_matrix(b,i))-base)/spread) for i in range(2)])
        v.append(vector(box,b))
        y.append(ci)
    for seed in range(22013,22053):
        p,b,q=case(seed,"bowl" if seed%2 else "multi")
        seek(p,b,budget=16,observer=gather)
    return np.concatenate(v),np.concatenate(y)


def fit(data,seed):
    x,y=data
    r=np.random.default_rng(seed)
    w=r.normal(0,.09,(x.shape[1],8))
    z=r.normal(0,.06,8)
    for _ in range(210):
        h=np.tanh(x@w)
        d=(h@z-y)/len(x)
        w-=.22*(x.T@((1-h*h)*d[:,None]*z[None,:])+.003*w)
        z-=.22*(h.T@d+.003*z)
    return {"matrix":w.tolist(),"output":z.tolist()}


def model(weights):
    w=np.array(weights["matrix"])
    z=np.array(weights["output"])
    return lambda box,b:int(np.argmax(np.tanh(vector(box,b)@w)@z))


def variation_axis(box,b):
    x=vector(box,b)
    return int(x[1,3]>x[0,3])

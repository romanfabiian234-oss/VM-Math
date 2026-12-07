"""Fit a cheap estimate of immediate exact pivot cost from small systems only."""
from math import log1p
import numpy as np
from algebra_pivot import screen,shadow,structural_fill,solve_pivot
from algebra_pivot_probe import generate


def vector(x,rows):
    i,j,p,rlen,degree,b,provenance,unit=x
    # Query independent and invariant to row/column labels.
    a=structural_fill(rows,i,j)
    return (1.,log1p(p),log1p(rlen),log1p(degree),log1p(b),
            log1p(provenance),float(unit),log1p(a),log1p(p-a))


def data():
    feats,labels=[],[]
    def gather(rows):
        shortlist=sorted(screen(rows),key=lambda x:(x[2],x[5],x[0],x[1]))[:12]
        for x in shortlist:
            fill,terms,width=shadow(rows,*x[:2])
            feats.append(vector(x,rows))
            labels.append(log1p(fill)+.20*log1p(terms)+.12*log1p(width))
    for seed in range(51200,51228):
        p=generate(seed,"sparse" if seed%2==0 else "band",8+seed%5)
        solve_pivot(*p,mode="markowitz",observer=gather)
    return np.array(feats),np.array(labels)


def fit(samples,seed,*,total=140):
    x,y=samples
    rng=np.random.default_rng(seed)
    main=rng.normal(0,.11,(x.shape[1],8))
    out=rng.normal(0,.1,8)
    for _ in range(total):
        h=np.tanh(x@main)
        de=(h@out-y)/len(y)
        main-=.023*(x.T@((1-h*h)*de[:,None]*out[None,:])+.01*main)
        out-=.023*(h.T@de+.01*out)
    return {"main":main.tolist(),"out":out.tolist()}


def rank(weights):
    main=np.array(weights["main"])
    h=np.array(weights["out"])
    def score(candidate,rows):
        return float(np.tanh(np.array(vector(candidate,rows))@main)@h)
    return score

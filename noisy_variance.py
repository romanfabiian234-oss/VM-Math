"""Tight variance range for mixtures of posterior measurement models."""
from dataclasses import dataclass
from fractions import Fraction as Q

from affine_slice import rational
from noisy_probability import inferred


@dataclass(frozen=True)
class Bound:
    status:str
    low:Q | None
    high:Q | None
    witness:tuple[int,int,Q] | None


def moments_bound(values):
    """Entries are (mean, variance) for models with positive evidence.

    At fixed mean, the largest attainable second moment is on a line
    segment of the convex hull of the (mean, second moment) points.
    Hence extrema require at most two posterior mixture weights.
    """
    points=tuple((rational(m),rational(v)) for m,v in values)
    if not points:
        return Bound('impossible',None,None,None)
    if len(points)>64 or any(v<0 for _,v in points):
        raise ValueError('variance range requires bounded valid models')
    variances=[v for _,v in points]
    low=min(variances)
    high=max(variances)
    best=variances.index(high)
    source=(best,best,Q(0))
    # t is the second model's posterior mixing weight.
    for i,(m,v) in enumerate(points):
        a=v+m*m
        for j,(n,w) in enumerate(points[i+1:],i+1):
            delta=n-m
            if not delta:
                continue
            b=w+n*n
            t=(b-a-2*m*delta)/(2*delta*delta)
            if 0<t<1:
                value=(1-t)*a+t*b-(m+t*delta)**2
                if value>high:
                    high,source=value,(i,j,t)
    return Bound('proved' if low==high else 'range',low,high,source)


def bound_variance(events, likelihoods, *, base=0, limit=4096):
    raw=tuple(events)
    models=tuple(likelihoods)
    if not 1<=len(models)<=64:
        raise ValueError('bounded measurement mechanisms required')
    results=[inferred(raw,k,base=base,limit=limit) for k in models]
    if any(r.status=='unresolved' for r in results):
        return Bound('unresolved',None,None,None)
    return moments_bound((r.mean,r.variance) for r in results if r.status=='exact')

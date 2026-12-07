"""One-dimensional proposals improve feasible upper bounds but prove no exclusions."""
from fractions import Fraction as Q
from box2d import validated,evaluate
from polynomial_extrema import isolate_over


def slice_candidates(p,box,x,axis):
    free=max((a[axis] for a in p),default=0)+1
    yl=[Q(0)]*free
    for powers,v in p.items():
        k=powers[axis]
        l=powers[1-axis]
        yl[k]+=v*x[1-axis]**l
    a,b=box[axis]
    vals={a,b,x[axis]}
    if len(yl)>1:
        try:
            enc,_=isolate_over(yl,a,b)
        except OverflowError:
            enc=None
        if enc is not None:
            vals.update((l+h)/2 for l,h in enc)
    return tuple((v,x[1]) if axis==0 else (x[0],v) for v in vals)


def propose(terms,rect,*,sweeps=3):
    p,b=validated(terms,rect)
    if not 1<=sweeps<=8:
        raise ValueError("candidate work bound")
    start=tuple(sum(k)/2 for k in b)
    corners=tuple((x,y) for x in b[0] for y in b[1])
    out=[]
    for z in (start,*corners):
        for _ in range(sweeps):
            for i in (0,1):
                z=min(slice_candidates(p,b,z,i),key=lambda t:evaluate(p,*t))
        out.append(z)
    return tuple(sorted(set(out)))

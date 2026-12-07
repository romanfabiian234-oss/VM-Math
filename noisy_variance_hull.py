"""Compute the upper convex envelope before taking exact variance extrema."""
from fractions import Fraction as Q

from affine_slice import rational
from noisy_variance import Bound


def hull_bound(values,*,limit=2048):
    items=tuple((rational(m),rational(v)) for m,v in values)
    if not items:
        return Bound('impossible',None,None,None)
    if type(limit) is not int or len(items)>limit or any(v<0 for _,v in items):
        raise ValueError('variance envelope outside contract')
    low=min(v for _,v in items)
    j=max(range(len(items)),key=lambda i:items[i][1])
    high=items[j][1]
    witness=(j,j,Q(0))
    up={}
    for i,(x,v) in enumerate(items):
        y=v+x*x
        if x not in up or y>up[x][0]:
            up[x]=(y,i)
    stack=[]
    for x,(y,i) in sorted(up.items()):
        while len(stack)>=2:
            a,b,_=stack[-2]
            c,d,_=stack[-1]
            if (d-b)*(x-c)>(y-d)*(c-a):
                break
            stack.pop()
        stack.append((x,y,i))
    for (a,b,i),(c,d,j) in zip(stack,stack[1:]):
        span=c-a
        t=(d-b-2*a*span)/(2*span*span)
        if 0<t<1:
            v=b+t*(d-b)-(a+t*span)**2
            if v>high:
                high,witness=v,(i,j,t)
    return Bound('proved' if high==low else 'range',low,high,witness)

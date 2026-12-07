"""Check convex affine quartics against constructed global minimizers."""
from collections import Counter
from fractions import Fraction as Q
from itertools import cycle
from math import comb
from time import perf_counter,process_time
import json
from affine_box import affine as A
from affine_convex import minimize,verify
from constrained_box import seek,check


def make(xt,yt,r,s,pressure):
    d={}
    for k in (2,4):
        for i in range(k+1):
            d[i,0]=d.get((i,0),0)+comb(k,i)*(-xt)**(k-i)
            d[0,i]=d.get((0,i),0)+comb(k,i)*(-yt)**(k-i)
    d[1,0]+=pressure*r
    d[0,1]+=pressure*s
    d[0,0]-=pressure*(r*xt+s*yt)
    return d


def run():
    cpu=process_time()
    output={}
    for family,press in (('inner',0),('new_edge',2),('vertex',2)):
        counts=Counter()
        wall=Counter()
        for n,r,s in zip(range(1,41),cycle((1,-2,3,2)),cycle((-3,4,2))):
            x,y=Q(2*n%23-11,17),Q(3*n%31-15,19)
            b=((-1,1),(-1,1))
            if family=='new_edge':
                guards=(A(r,s,-r*x-s*y),)
            elif family=='inner':
                guards=(A(r,s,1-r*x-s*y),)
            else:
                r=s=1
                guards=(A(1,0,-x),A(0,1,-y))
            p=make(x,y,r,s,press)
            tol=Q(1,10000)
            for edge in ("never","always","lazy"):
                tag=edge+"_"
                t=perf_counter()
                q=minimize(p,b,guards,edge=edge,tol=tol)
                assert verify(p,b,guards,q,tol=tol) and q.lo<=0<=q.hi,(family,n,edge,q)
                wall[tag]+=perf_counter()-t
                counts[tag+q.status]+=1
            t=perf_counter()
            base=seek(p,b,guards,tol=tol,budget=24)
            assert check(p,b,guards,base,tol=tol) and base.lower<=0<=base.upper
            wall['generic_']+=perf_counter()-t
            counts['generic_'+base.status]+=1
        output[family]={"counts":counts,"wall_ms":{k:round(v*1000,2) for k,v in wall.items()}}
    return dict(cases=120,tolerance='1/10000',groups=output,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

"""Exact real-polyhedral supremum vs attained maximum, including strict faces."""
import argparse
import collections
import itertools
import random
from fractions import Fraction
from pathlib import Path

from experiment_queue import atomic
from research_integer_recession_v644 import geometry


def components(rows):
    for s,t in itertools.product((-1,1),repeat=2):
        vs,rs=geometry([*rows,(-s,0,0),(0,-t,0)])
        if vs:
            yield vs,rs


def witness(rows,strict):
    parts=list(components(rows))
    if not parts:
        return None
    if not strict:
        return parts[0][0][0]
    chosen=[]
    for a,b,c in strict:
        point=None
        for vs,rs in parts:
            candidates=[(x,y) for x,y in vs if a*x+b*y<c]
            if candidates:
                point=candidates[0]
                break
            ds=[(dx,dy) for dx,dy in rs if a*dx+b*dy<0]
            if ds:
                x,y=vs[0]
                dx,dy=ds[0]
                point=x+dx,y+dy
                break
        if point is None:
            return None
        chosen.append(point)
    w=tuple(sum(v[i] for v in chosen)/len(chosen) for i in (0,1))
    assert all(a*w[0]+b*w[1]<c for a,b,c in strict)
    return w


def sup(rows,strict,obj):
    """Return feasible rational point, exact bound and optional attainment."""
    close=[tuple(map(Fraction,row)) for row in [*rows,*strict]]
    strict=[tuple(map(Fraction,row)) for row in strict]
    # Scale normal coefficients before geometry (which expects integral normals).
    import math
    def geomrow(row):
        a,b,c=row
        d=math.lcm(a.denominator,b.denominator,c.denominator)
        return int(a*d),int(b*d),int(c*d)
    close=list(map(geomrow,close))
    a,b=map(Fraction,obj)
    w=witness(close,strict)
    if w is None:
        return ("infeasible",)
    vertices=[]
    for vs,rs in components(close):
        for dx,dy in rs:
            if a*dx+b*dy>0:
                return "unbounded",w,(dx,dy)
        vertices.extend(vs)
    v=max(vertices,key=lambda xy:a*xy[0]+b*xy[1])
    z=a*v[0]+b*v[1]
    face=witness(close+[geomrow((a,b,z)),geomrow((-a,-b,-z))],strict)
    if face is not None:
        return "max",z,face
    # v itself may violate strictness; interpolating v toward w constructs a feasible
    # sequence at all positive weights. w is feasible, v is a closure optimizer.
    return "sup_only",z,w,v


def axis(lo,hi,cl,ch,a):
    if lo is not None and hi is not None and (lo>hi or lo==hi and not (cl and ch)):
        return "empty",None
    if a==0:
        return "max",Fraction()
    if a>0:
        if hi is None: return "unbounded",None
        return ("max" if ch else "sup_only"),a*hi
    if lo is None: return "unbounded",None
    return ("max" if cl else "sup_only"),a*lo


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    rng=random.Random(314159647)
    stats=collections.Counter()
    for _ in range(1760):
        h,k=rng.randint(-9,9),rng.randint(-9,9)
        a,b=rng.randint(-6,6),rng.randint(-6,6)
        p,q=rng.randint(-9,9),rng.randint(-9,9)
        M=(1,h,k,1+h*k)
        rows=[]
        strict=[]
        expected=[]
        for P,Q,C,o in [(M[0],M[1],p,a),(M[2],M[3],q,b)]:
            lo=rng.choice([None,Fraction(rng.randint(-8,8),rng.randint(1,5))])
            hi=rng.choice([None,Fraction(rng.randint(-8,8),rng.randint(1,5))])
            cl,ch=rng.randrange(2),rng.randrange(2)
            if lo is not None: (rows if cl else strict).append((-P,-Q,C-lo))
            if hi is not None: (rows if ch else strict).append((P,Q,hi-C))
            expected.append(axis(lo,hi,cl,ch,o))
        categories=[k for k,v in expected]
        cat=("infeasible" if "empty" in categories else "unbounded" if "unbounded" in categories
            else "sup_only" if "sup_only" in categories else "max")
        aa=a*M[0]+b*M[2]
        bb=a*M[1]+b*M[3]
        got=sup(rows,strict,(aa,bb))
        assert got[0]==cat
        stats[cat]+=1
        def value(w): return aa*w[0]+bb*w[1]
        def feasible(w): return all(A*w[0]+B*w[1]<=C for A,B,C in rows) and all(A*w[0]+B*w[1]<C for A,B,C in strict)
        if cat=="infeasible":
            continue
        if cat=="unbounded":
            assert feasible(got[1]) and value(got[2])>0
            assert feasible(tuple(x+37*d for x,d in zip(got[1],got[2])))
            continue
        assert got[1]==expected[0][1]+expected[1][1]-a*p-b*q
        assert feasible(got[2])
        if cat=="max":
            assert value(got[2])==got[1]
        else:
            w,v=got[2:]
            assert value(v)==got[1]
            for denom in (3,31,10**16):
                seq=tuple((a+(denom-1)*b)/denom for a,b in zip(w,v))
                assert feasible(seq) and value(seq)==got[1]-(got[1]-value(w))/denom
    # Dropping strictness alone creates a closure point but not feasible original inputs.
    assert sup([(-1,0,-1)],[(1,0,1)],(1,0))==("infeasible",)
    # A max may occur on a non-vertex in the open part of an optimal face.
    assert sup([(0,1,0),(0,-1,0)],[(-1,0,0),(1,0,1)],(0,1))==("max",0,(Fraction(1,2),0))
    atomic(args.out,dict(route="real_open_domain_supremum_exact_not_language",
                         analytically_checked=1760,counts=dict(stats)))
if __name__=="__main__":
    main()

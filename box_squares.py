"""Sum-of-squares input certificates, checked by exact expansion."""
from dataclasses import dataclass
from fractions import Fraction as Q
from box2d import validated,evaluate,bernstein


@dataclass(frozen=True)
class Squares:
    status:str
    lo:Q|None=None
    hi:Q|None=None
    point:tuple=()
    evaluated:int=0


def expanded(parts,offset):
    if type(offset) not in (int,Q) or len(parts)>12:
        raise ValueError("bounded SOS representation")
    dst={(0,0):Q(offset)}
    for w,f in parts:
        if type(w) not in (int,Q) or w<0:
            raise ValueError("nonnegative weights")
        for (i,j),a in f.items():
            for (k,l),b in f.items():
                x=(i+k,j+l)
                dst[x]=dst.get(x,Q(0))+w*a*b
    return {k:v for k,v in dst.items() if v}


def check_expansion(terms,rect,parts,offset):
    p,b=validated(terms,rect)
    fs=tuple((w,validated(f,b)[0]) for w,f in parts)
    return p,b,fs,expanded(fs,offset)==p


def lower(parts,box,offset):
    v=Q(offset)
    for w,f in parts:
        b=bernstein(f,box)
        low=min(min(t) for t in b)
        high=max(max(t) for t in b)
        if low>0:
            v+=w*low*low
        elif high<0:
            v+=w*high*high
    return v


def explore(parts,rect):
    points={tuple(sum(a)/2 for a in rect)}
    points.update((x,y) for x in rect[0] for y in rect[1])
    for axis in (0,1):
        base=[(1,0),(0,1)][axis]
        for weight,g in parts:
            if not weight or set(g)-{(0,0),base} or not g.get(base):
                continue
            c=-g.get((0,0),0)/g[base]
            if not rect[axis][0]<=c<=rect[axis][1]:
                continue
            opposite=1-axis
            for w,p in parts:
                raw={}
                for exp,k in p.items():
                    j=exp[opposite]
                    raw[j]=raw.get(j,0)+k*c**exp[axis]
                for_later={j:k for j,k in raw.items() if k}
                if set(for_later)-{0,1} or not for_later.get(1):
                    continue
                t=-for_later.get(0,0)/for_later[1]
                if rect[opposite][0]<=t<=rect[opposite][1]:
                    points.add((c,t) if axis==0 else (t,c))
    return points


def certify(terms,rect,parts,offset,*,tol=Q(1,10000)):
    p,b,ps,good=check_expansion(terms,rect,parts,offset)
    if not good:
        return Squares("different_polynomial")
    pairs=explore(ps,b)
    upper,at=min((evaluate(p,*t),t) for t in pairs)
    lo=lower(ps,b,offset)
    return Squares("enclosed" if upper-lo<=tol else "bound",lo,upper,at,len(pairs))


def check(terms,rect,parts,offset,record,*,tol=Q(1,10000)):
    p,b,ps,valid=check_expansion(terms,rect,parts,offset)
    if not valid:
        return record.status=="different_polynomial" and record.lo is None
    if record.status not in ("enclosed","bound") or len(record.point)!=2:
        return False
    return (all(d<=x<=e for (d,e),x in zip(b,record.point)) and
            record.lo==lower(ps,b,offset) and record.hi==evaluate(p,*record.point)
            and record.lo<=record.hi and (record.status=="enclosed")== (record.hi-record.lo<=tol))

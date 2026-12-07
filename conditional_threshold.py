"""Exact tail probability without materializing already decided outcome sums."""
from dataclasses import dataclass
from fractions import Fraction as Q

from affine_slice import rational


@dataclass(frozen=True)
class Tail:
    status:str
    evidence:Q | None
    tail:Q | None
    peak:int
    treated:int


def chance(events, observed, threshold, *, base=0, limit=6000, collapse=True, max_bits=8192, max_work=2_000_000):
    if (any(type(z) is not int for z in (observed,threshold,base,limit,max_bits,max_work)) or
        min(limit,max_bits,max_work)<1 or type(collapse) is not bool):
        raise ValueError('integers and positive resource limits required')
    events=tuple((a,b,rational(p)) for a,b,p in events)
    if any(type(a) is not int or type(b) is not int or not 0<=p<=1 for a,b,p in events):
        raise ValueError('invalid event')
    e=[]
    for a,b,p in events:
        if p==1:
            observed-=a
            base+=b
        elif p:
            e.append((a,b,p.numerator,p.denominator))
    a0,a1=sum(min(0,a) for a,_,_,_ in e),sum(max(0,a) for a,_,_,_ in e)
    b0,b1=sum(min(0,b) for _,b,_,_ in e),sum(max(0,b) for _,b,_,_ in e)
    if not a0<=observed<=a1:
        return Tail('impossible',Q(0),None,0,0)
    # flag True/False means the remaining events cannot change the answer
    # predicate; preserve its observation sum separately.
    states={(0,None,base):1}
    den,peak,visited=1,1,0
    for a,b,u,v in e:
        a0-=min(0,a)
        a1-=max(0,a)
        b0-=min(0,b)
        b1-=max(0,b)
        den*=v
        if den.bit_length()>max_bits:
            return Tail('unresolved',None,None,peak,visited)
        next_={}
        for (x,flag,y),mass in states.items():
            for da,db,p in ((0,0,v-u),(a,b,u)):
                visited+=1
                if visited>max_work:
                    return Tail('unresolved',None,None,peak,visited)
                xx=x+da
                if not xx+a0<=observed<=xx+a1:
                    continue
                if flag is None:
                    yy=y+db
                    ff=True if collapse and yy+b0>=threshold else False if collapse and yy+b1<threshold else None
                    key=(xx,ff,yy if ff is None else 0)
                else:
                    key=(xx,flag,0)
                next_[key]=next_.get(key,0)+p*mass
                peak=max(peak,len(next_))
                if len(next_)>limit:
                    return Tail('unresolved',None,None,peak,visited)
        if not next_:
            return Tail('impossible',Q(0),None,peak,visited)
        states=next_
    evidence=sum(m for (x,f,y),m in states.items() if x==observed)
    if not evidence:
        return Tail('impossible',Q(0),None,peak,visited)
    tail=sum(m for (x,f,y),m in states.items() if x==observed and (f is True or f is None and y>=threshold))
    return Tail('exact',Q(evidence,den),Q(tail,evidence),peak,visited)

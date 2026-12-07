"""Exact conditional moments for independent, explicitly specified binary events."""
from dataclasses import dataclass
from fractions import Fraction as Q

from affine_slice import rational


@dataclass(frozen=True)
class Moments:
    status:str
    evidence:Q | None
    mean:Q | None
    variance:Q | None
    peak:int
    transitions:int


def condition(events, observed, *, base=0, limit=4096, max_steps=2_000_000):
    """Each event contributes (a,b) with probability p, else zero.

    Events must actually be independent. Conditioning on the observed
    total does not leave them independent; direct marginal multiplication
    after observing the total is not performed.
    """
    if type(observed) is not int or type(base) is not int or any(
        type(v) is not int or v<1 for v in (limit,max_steps)):
        raise ValueError('integer totals and positive resource bounds required')
    seq=[]
    for a,b,raw in events:
        p=rational(raw)
        if type(a) is not int or type(b) is not int or not 0<=p<=1:
            raise ValueError('invalid event or probability')
        if p==0:
            continue
        if p==1:
            observed-=a
            base+=b
            continue
        seq.append((a,b,p))
    lo,hi=sum(min(0,a) for a,_,_ in seq),sum(max(0,a) for a,_,_ in seq)
    if not lo<=observed<=hi:
        return Moments('impossible',Q(0),None,None,0,0)
    front={0:(Q(1),Q(base),Q(base*base))}
    peak,transitions=1,0
    for a,b,p in seq:
        lo-=min(0,a)
        hi-=max(0,a)
        new={}
        for q,(mass,u,v) in front.items():
            for obs_shift,ans_shift,prob in ((0,0,1-p),(a,b,p)):
                transitions+=1
                if transitions>max_steps:
                    return Moments('unresolved',None,None,None,peak,transitions)
                key=q+obs_shift
                if not key+lo<=observed<=key+hi:
                    continue
                r,s,t=new.get(key,(Q(0),Q(0),Q(0)))
                d=ans_shift
                new[key]=(r+prob*mass,s+prob*(u+d*mass),t+prob*(v+2*d*u+d*d*mass))
                peak=max(peak,len(new))
                if len(new)>limit:
                    return Moments('unresolved',None,None,None,peak,transitions)
        if not new:
            return Moments('impossible',Q(0),None,None,peak,transitions)
        front=new
    if observed not in front:
        return Moments('impossible',Q(0),None,None,peak,transitions)
    mass,first,second=front[observed]
    mean=first/mass
    return Moments('exact',mass,mean,second/mass-mean*mean,peak,transitions)

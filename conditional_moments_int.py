"""Carry integer mass and moment numerators with one shared denominator."""
from fractions import Fraction as Q

from affine_slice import rational
from conditional_moments import Moments


def condition_int(events,observed,*,base=0,limit=4096,max_steps=2_000_000,max_bits=8192):
    if type(observed) is not int or type(base) is not int or any(
        type(z) is not int or z<1 for z in (limit,max_steps,max_bits)):
        raise ValueError('integer totals and positive resource bounds required')
    events=tuple((a,b,rational(p)) for a,b,p in events)
    if any(type(a) is not int or type(b) is not int or not 0<=p<=1 for a,b,p in events):
        raise ValueError('invalid event')
    events=tuple((a,b,p.numerator,p.denominator) for a,b,p in events if p)
    lo=sum(a if u==v else min(0,a) for a,b,u,v in events)
    hi=sum(a if u==v else max(0,a) for a,b,u,v in events)
    if not lo<=observed<=hi:
        return Moments('impossible',Q(0),None,None,0,0)
    if max(abs(base).bit_length(), max((abs(b).bit_length() for _,b,_,_ in events),default=0))*2>max_bits:
        return Moments('unresolved',None,None,None,0,0)
    front={0:(1,base,base*base)}
    factor=1
    peak,n=1,0
    for a,b,u,v in events:
        lo-=a if u==v else min(a,0)
        hi-=a if u==v else max(a,0)
        factor*=v
        if factor.bit_length()>max_bits:
            return Moments('unresolved',None,None,None,peak,n)
        new={}
        options=((a,b,u),) if u==v else ((0,0,v-u),(a,b,u))
        for s,(mass,z,z2) in front.items():
            for dx,dy,k in options:
                n+=1
                if n>max_steps:
                    return Moments('unresolved',None,None,None,peak,n)
                i=s+dx
                if not i+lo<=observed<=i+hi:
                    continue
                r,t,w=new.get(i,(0,0,0))
                add=(r+mass*k,t+(z+dy*mass)*k,w+(z2+2*dy*z+dy*dy*mass)*k)
                if any(abs(q).bit_length()>max_bits for q in add):
                    return Moments('unresolved',None,None,None,peak,n)
                new[i]=add
                peak=max(peak,len(new))
                if len(new)>limit:
                    return Moments('unresolved',None,None,None,peak,n)
        if not new:
            return Moments('impossible',Q(0),None,None,peak,n)
        front=new
    if observed not in front:
        return Moments('impossible',Q(0),None,None,peak,n)
    mass,a,b=front[observed]
    mean=Q(a,mass)
    return Moments('exact',Q(mass,factor),mean,Q(b,mass)-mean*mean,peak,n)

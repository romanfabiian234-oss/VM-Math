"""Lift rational rows to verified integer rows and keep rational fallback explicit."""
import numpy as np

from adaptive_system_width import pad
from discrete_fraction_runtime import divide,presence
from discrete_gcd_runtime import execute as gcd
from discrete_linear_system import jvp
from discrete_rational_runtime import product_bits
from fused_learned_system import fused_minors


def lift(s,n,d,b,limit):
    if n.ndim!=2 or n.shape[0]!=6 or n.shape!=d.shape or s.shape!=(6,) or not n.shape[-1]<=limit<=30:
        raise ValueError("six aligned typed coefficients in bounded registers")
    if any(a.dtype.kind not in "biu" or np.any((a<0)|(a>1)) for a in (s,n,d)):
        raise ValueError("invalid bits")
    table,gate,adder,enable=b;table.validate()
    nr=pad(n,limit);dr=pad(d,limit);dn=dr.reshape(2,3,limit)
    present=presence(dr,table).reshape(2,3)
    work={"gcd":0,"divide":0,"product":0}
    if not present.all():
        return None,{"reason":"zero_input_denominator","work":work}
    q=dn[:,0].copy()
    for j in (1,2):
        factor,a,_=gcd(q,dn[:,j],table);work["gcd"]+=2
        u,r,c,_=divide(q,factor,table,gate);work["divide"]+=2
        prod,z=product_bits(u,dn[:,j],adder,enable);work["product"]+=2
        if not (a==1).all() or not(c==1).all() or presence(r,table).any() or z.any():
            return None,{"reason":"uncertified_lcm","work":work}
        if presence(prod[:,:-limit],table).any():
            return None,{"reason":"lcm_bound","work":work}
        q=prod[:,-limit:]
    lcms=np.repeat(q,3,axis=0)
    mul,rem,ok,_=divide(lcms,dr,table,gate);work["divide"]+=6
    prod,over=product_bits(nr,mul,adder,enable);work["product"]+=6
    if not (ok==1).all() or presence(rem,table).any() or over.any():
        return None,{"reason":"uncertified_lift","work":work}
    if presence(prod[:,:-limit],table).any():return None,{"reason":"coefficient_bound","work":work}
    value=prod[:,-limit:]
    D,p=product_bits(value,dr,adder,enable);N,q2=product_bits(nr,lcms,adder,enable);work["product"]+=12
    if p.any() or q2.any() or not np.array_equal(D,N):
        return None,{"reason":"uncertified_reconstruction","work":work}
    return value,{"reason":"verified","lcms":q,"work":work}


def solve_lifted(s,n,d,b,ar,clf,pivot,*,limit=24,shadow=False):
    one=np.zeros(n.shape[-1],dtype=np.uint8);one[-1]=1
    if (d==one).all():
        r=fused_minors(s,pad(n,limit),pad(d,limit),b,ar,clf,pivot)
        return dict(result=r,lift={"reason":"already_integer","work":{}},roots=None,branch="integer")
    v,cert=lift(s,n,d,b,limit)
    if v is not None and not shadow:
        one=np.zeros(limit,dtype=np.uint8);one[-1]=1
        r=fused_minors(s,v,np.repeat(one[None],6,axis=0),b,ar,clf,pivot)
        if r["status"]!="overflow":
            return dict(result=r,lift=cert,roots=v,branch="lifted")
        # Lifting preserves semantics, not width behavior; widening the stored scale
        # may introduce an intermediate limitation the original rational path avoids.
        branch="lift_overflow_original"
    else:branch="shadow" if v is not None else "lift_unavailable"
    r=jvp(s,pad(n,limit),pad(d,limit),b,ar,clf,pivot)
    return dict(result=r,lift=cert,roots=v,branch=branch)

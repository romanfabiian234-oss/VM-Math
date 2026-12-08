"""Independently checked learned primitive-row normalization for integer systems."""
import numpy as np

from discrete_fraction_runtime import divide,presence
from discrete_gcd_runtime import execute as gcd
from discrete_rational_runtime import product_bits

from adaptive_system_width import adaptive


def primitive_rows(signs,numerators,denominators,arith):
    """Return candidate roots and certificate; never divide only part of a row."""
    if (numerators.shape!=(6,16) or denominators.shape!=numerators.shape or signs.shape!=(6,)
            or any(a.dtype.kind not in "biu" or np.any((a<0)|(a>1)) for a in (signs,numerators,denominators))):
        raise ValueError("expected six typed bounded signed rational registers")
    table,gate,adder,enable=arith
    table.validate()
    n=numerators.copy();one=np.zeros(16,dtype=np.uint8);one[-1]=1
    stats={"gcd_calls":0,"division_calls":0,"reconstruction_calls":0}
    rows=[]
    for i in (0,3):
        lhs=numerators[i:i+3]
        unit_rows=(denominators[i:i+3]==one).all()
        if not unit_rows or not presence(lhs,table).any():
            rows.append(dict(state="nonintegral" if not unit_rows else "all_zero",gcd=None));continue
        left,p,_=gcd(lhs[:1],lhs[1:2],table)
        g,q,_=gcd(left,lhs[2:3],table)
        stats["gcd_calls"]+=2
        if p[0]!=1 or q[0]!=1 or not presence(g,table)[0]:
            rows.append(dict(state="uncertified_gcd",gcd=None));continue
        if (g[0]==one).all():
            rows.append(dict(state="primitive",gcd=g[0]));continue
        roots,remainder,status,_=divide(lhs,np.repeat(g,3,axis=0),table,gate)
        stats["division_calls"]+=3
        rec,carry=product_bits(roots,np.repeat(g,3,axis=0),adder,enable)
        stats["reconstruction_calls"]+=3
        if not (status==1).all() or presence(remainder,table).any() or carry.any() or not np.array_equal(
                rec,np.pad(lhs,((0,0),(rec.shape[1]-16,0)))):
            rows.append(dict(state="uncertified_division",gcd=g[0]));continue
        n[i:i+3]=roots
        rows.append(dict(state="divided",gcd=g[0]))
    return n,rows,stats


def solve_normalized(s,n,d,backend,ar,cl,pv,*,shadow=False,initial=16,limit=24,reuse=True):
    roots,cert,work=primitive_rows(s,n,d,backend)
    answer=adaptive(s,n if shadow else roots,d,backend,ar,cl,pv,initial=initial,limit=limit,reuse=reuse)
    answer.update(normalization=cert,roots=roots,normalization_work=work)
    return answer

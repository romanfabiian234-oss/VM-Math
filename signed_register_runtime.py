"""Bounded signed rational registers with a learned sign-route transition."""
import numpy as np

from discrete_fraction_runtime import presence
from discrete_rational_runtime import rational


def execute_registers(signs,numerators,denominators,program,backend,routes,trace=False):
    if not all(isinstance(a,np.ndarray) for a in (signs,numerators,denominators,program,routes)):
        raise ValueError("register input must be arrays")
    if numerators.ndim!=3 or numerators.shape!=denominators.shape or signs.shape!=numerators.shape[:2]:
        raise ValueError("wrong register shapes")
    n,k,w=numerators.shape
    if not (1<=n<=4096 and 1<=k<=8 and 1<=w<=30):
        raise ValueError("register shape exceeds tested limits")
    if program.ndim!=3 or program.shape[0]!=n or program.shape[2]!=3 or not 1<=program.shape[1]<=12 or program.dtype.kind not in "iu":
        raise ValueError("bad plan format")
    if any(x.dtype.kind not in "biu" or np.any((x!=0)&(x!=1)) for x in (signs,numerators,denominators,routes)) or routes.shape!=(2,2,2):
        raise ValueError("invalid bit")
    routes=routes.astype(np.uint8,copy=False)
    tables,gate,adder,enable=backend
    tables.validate()
    total=k+program.shape[1]
    ra=np.zeros((n,total,w),dtype=np.uint8);rb=ra.copy();rs=np.zeros((n,total),dtype=np.uint8)
    ra[:,:k]=numerators;rb[:,:k]=denominators
    nonzero=presence(ra[:,:k].reshape(-1,w),tables).reshape(n,k)
    rs[:,:k]=signs*nonzero
    valid_start=presence(rb[:,:k].reshape(-1,w),tables).reshape(n,k).all(1)
    code=np.where(valid_start,1,-1).astype(np.int8)
    first=np.full(n,-1,dtype=np.int16);records=[]
    for t in range(program.shape[1]):
        active=np.flatnonzero(code==1)
        if not len(active):break
        op,l,r=program[active,t].T
        legal=((op==0)|(op==1))&(l>=0)&(l<k+t)&(r>=0)&(r<k+t)
        bad=active[~legal];code[bad]=-2;first[bad]=t
        cur=active[legal]
        if not len(cur):continue
        op,l,r=(z[legal] for z in (op,l,r))
        ls,rrs=rs[cur,l],rs[cur,r]
        mode=routes[op,ls,rrs]
        abs_neg,num,den,st,_=rational(ra[cur,l],rb[cur,l],ra[cur,r],rb[cur,r],
                                      mode,tables,gate,adder,enable)
        over=presence(num[:,:-w],tables)|presence(den[:,:-w],tables)
        output_sign=(adder[ls,abs_neg.astype(np.uint8),0]&1)*presence(num,tables)
        good=(st==1)&(over==0)
        code[cur[~good]]=np.where(st[~good]!=1,-4,-3)
        first[cur[~good]]=t
        now=cur[good]
        ra[now,k+t]=num[good,-w:];rb[now,k+t]=den[good,-w:];rs[now,k+t]=output_sign[good]
        if trace:records.append((t,now.copy(),ra[now,k+t].copy(),rb[now,k+t].copy(),rs[now,k+t].copy(),mode[good].copy()))
    terminal=code==1
    out_n=np.where(terminal[:,None],ra[:,-1],0)
    out_d=np.where(terminal[:,None],rb[:,-1],0)
    out_s=rs[:,-1]*terminal
    return out_s,out_n,out_d,code,first,records

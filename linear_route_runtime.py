"""Typed one-variable affine route using learned role selection and residual states."""
import numpy as np

from discrete_fraction_runtime import presence
from four_op_register_runtime import execute

UNIQUE,NONE,ALL=range(3)


def finish(s,n,d,backend,arith_routes,decide):
    if decide.shape!=(2,2) or decide.dtype.kind not in "iu" or np.any((decide<0)|(decide>ALL)):
        raise ValueError("invalid learned terminal table")
    nt=(presence(n[:,0],backend[0]),presence(n[:,1],backend[0]))
    branch=decide[nt]
    states=branch.astype(np.int8,copy=True)
    solution=np.zeros_like(n[:,0]);den=np.zeros_like(d[:,0]);sign=np.zeros(len(n),dtype=np.uint8)
    ids=np.flatnonzero(branch==UNIQUE)
    if len(ids):
        instr=np.tile(np.asarray([[[3,1,0]]],dtype=np.int16),(len(ids),1,1))
        sg,x,y,code,_,_=execute(s[ids],n[ids],d[ids],instr,backend,arith_routes)
        exact=code==1
        states[ids[~exact]]=code[~exact]
        sign[ids[exact]]=sg[exact];solution[ids[exact]]=x[exact];den[ids[exact]]=y[exact]
    return states,sign,solution,den


def solve(tags,s,n,d,selector,decide,backend,arith_routes):
    if not all(isinstance(x,np.ndarray) for x in (tags,s,n,d)):
        raise ValueError("typed inputs are bit arrays")
    if n.ndim!=3 or d.shape!=n.shape or n.shape[1]!=4 or tags.shape!=(*n.shape[:2],2) or s.shape!=n.shape[:2]:
        raise ValueError("expected four tagged finite rational terms")
    if any(a.dtype.kind not in "biu" or np.any((a!=0)&(a!=1)) for a in (tags,s,n,d)):
        raise ValueError("not bits")
    b,_,w=n.shape
    if not(1<=b<=4096 and 1<=w<=30):raise ValueError("bad width or batch")
    tags=tags.astype(np.uint8,copy=False)
    if selector.shape!=(2,2,4) or not np.isfinite(selector).all():raise ValueError("invalid learned selector")
    # Schema validation doesn't decide how to rearrange or solve the equation.
    typed=np.asarray([len({tuple(z) for z in v})==4 for v in tags])
    logits=selector[tags[:,:,0],tags[:,:,1]]
    at=logits.argmax(1)
    distinct=np.asarray([len(set(k.tolist()))==4 for k in at])
    valid=typed&distinct
    status=np.where(typed,-8,-7).astype(np.int8)
    indices=np.full((b,4),-1,dtype=np.int16)
    rs=np.zeros((b,2),dtype=np.uint8);ra=np.zeros((b,2,w),dtype=np.uint8);rb=ra.copy()
    sg=np.zeros(b,dtype=np.uint8);x=np.zeros((b,w),dtype=np.uint8);y=x.copy()
    idx=np.flatnonzero(valid)
    if len(idx):
        chosen=at[idx]
        indices[idx]=chosen
        ops=np.stack((np.stack((np.ones(len(idx)),chosen[:,0],chosen[:,1]),axis=1),
                      np.stack((np.ones(len(idx)),chosen[:,2],chosen[:,3]),axis=1)),axis=1).astype(np.int16)
        _,_,_,code,_,j=execute(s[idx],n[idx],d[idx],ops,backend,arith_routes,trace=True)
        for step,lanes,a,dd,sign,_ in j:
            k=idx[lanes]
            ra[k,step]=a;rb[k,step]=dd;rs[k,step]=sign
        suffix=idx[code==1]
        status[idx[code!=1]]=code[code!=1]
        if len(suffix):
            z,f,p,q=finish(rs[suffix],ra[suffix],rb[suffix],backend,arith_routes,decide)
            status[suffix]=z;sg[suffix]=f;x[suffix]=p;y[suffix]=q
    return status,sg,x,y,indices,(rs,ra,rb)

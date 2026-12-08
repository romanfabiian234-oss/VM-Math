"""Execute only learned enum transitions over bit lanes; no oracle/fallback here."""
from dataclasses import dataclass

import numpy as np

HL,HR,SH_BOTH,SH_LEFT,SH_RIGHT,SUB_LEFT,SUB_RIGHT=range(7)


@dataclass(frozen=True)
class Tables:
    cmp: np.ndarray       # [previous relation, lhs bit, rhs bit]
    seen: np.ndarray      # [previous presence, current bit]
    dispatch: np.ndarray  # [relation, lhs present, rhs present, lhs LSB, rhs LSB]
    sub: np.ndarray       # [minuend bit, subtrahend bit, predicted prior borrow]

    def validate(self):
        for t, shape, top in (
            (self.cmp,(3,2,2),3),(self.seen,(2,2),2),
            (self.dispatch,(3,2,2,2,2),7),(self.sub,(2,2,2),4),
        ):
            if t.shape!=shape or t.dtype.kind not in "iu" or np.any(t<0) or np.any(t>=top):
                raise ValueError("malformed learned transition table")


def subtract_lanes(a,b,learned):
    out=np.zeros_like(a)
    borrow=np.zeros(len(a),dtype=np.uint8)
    for j in range(a.shape[1]-1,-1,-1):
        prediction=learned[a[:,j],b[:,j],borrow]
        out[:,j]=prediction & 1
        borrow=prediction >> 1
    return out,borrow


def execute(left,right,learned,trace=False):
    learned.validate()
    if not isinstance(left,np.ndarray) or not isinstance(right,np.ndarray) or left.shape!=right.shape:
        raise ValueError("two aligned arrays of input bits required")
    if left.ndim!=2 or not 1<=left.shape[1]<=64 or not len(left) or len(left)>65536:
        raise ValueError("width/batch exceeds verified runtime")
    if left.dtype.kind not in "biu" or right.dtype.kind not in "biu" or np.any((left!=0)&(left!=1)) or np.any((right!=0)&(right!=1)):
        raise ValueError("not a bit array")
    a,b=left.astype(np.uint8,copy=True),right.astype(np.uint8,copy=True)
    n,width=a.shape
    shift=np.zeros(n,dtype=np.int16)
    status=np.zeros(n,dtype=np.int8)  # 0 active, 1 accepted terminal, -1 invalid predicted borrow, -2 step cap
    result=np.zeros_like(a); journal=[]
    for _ in range(4*width+6):
        lanes=np.flatnonzero(status==0)
        if not len(lanes):break
        u,v=a[lanes],b[lanes]
        order=np.ones(len(lanes),dtype=np.uint8)
        seen_u=np.zeros_like(order);seen_v=np.zeros_like(order)
        for j in range(width):
            lhs,rhs=u[:,j],v[:,j]
            order=learned.cmp[order,lhs,rhs]
            seen_u=learned.seen[seen_u,lhs]
            seen_v=learned.seen[seen_v,rhs]
        act=learned.dispatch[order,seen_u,seen_v,u[:,-1],v[:,-1]]
        if trace:journal.append((lanes.copy(),u.copy(),v.copy(),shift[lanes].copy(),act.copy()))
        halt=(act==HL)|(act==HR)
        if halt.any():
            chosen=np.where((act[halt]==HL)[:,None],u[halt],v[halt])
            done=lanes[halt]
            source=np.arange(width)[None,:]+shift[done,None]
            result[done]=np.take_along_axis(chosen,source.clip(0,width-1),axis=1)*(source<width)
            status[done]=1
        for method in (SH_BOTH,SH_LEFT,SH_RIGHT):
            sub=act==method
            ids=lanes[sub]
            if method in (SH_BOTH,SH_LEFT):
                a[ids,1:]=u[sub,:-1];a[ids,0]=0
            if method in (SH_BOTH,SH_RIGHT):
                b[ids,1:]=v[sub,:-1];b[ids,0]=0
            if method==SH_BOTH:shift[ids]+=1
        for method,left_is_first in ((SUB_LEFT,True),(SUB_RIGHT,False)):
            selected=act==method
            if not selected.any():continue
            ids=lanes[selected]
            x,y=(u[selected],v[selected]) if left_is_first else (v[selected],u[selected])
            z,end_borrow=subtract_lanes(x,y,learned.sub)
            if left_is_first:a[ids]=z
            else:b[ids]=z
            status[ids[end_borrow!=0]]=-1
    status[status==0]=-2
    return result,status,journal

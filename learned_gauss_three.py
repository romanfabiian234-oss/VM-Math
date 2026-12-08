"""Learned row selection and bounded rational elimination for typed 3×3 systems."""
import numpy as np

from discrete_fraction_runtime import compare_lanes,presence
from four_op_register_runtime import execute

UNIQUE,NONE,RANK_ONE,RANK_TWO,PLANE=range(5)
ERR={-1:"zero_denominator",-2:"program_error",-3:"overflow",-4:"arithmetic_error",-5:"division_by_zero"}


def work_row(s,n,d,plan,b,ar):
    code=np.tile(np.asarray(plan,dtype=np.int16)[None],(4,1,1))
    a,x,y,z,e,tr=execute(s,n,d,code,b,ar,trace=True)
    count=sum(len(l) for _,l,*_ in tr)+int((z!=1).sum())
    return (a,x,y),z,e,count


def certify(s,n,d):
    return tuple(x.copy() for x in (s,n,d))


def gauss(s,n,d,b,ar,select,decide):
    if (n.ndim!=3 or n.shape[:2]!=(3,4) or n.shape!=d.shape or s.shape!=(3,4) or not 1<=n.shape[-1]<=30
            or any(x.dtype.kind not in "biu" or np.any((x!=0)&(x!=1)) for x in (s,n,d))):
        raise ValueError("expected 3x4 signed rational registers")
    if select.shape!=(2,)*6 or decide.shape!=(4,2) or select.dtype.kind not in "iu" or decide.dtype.kind not in "iu" or np.any(
            (select<0)|(select>3)) or np.any((decide<0)|(decide>4)):
        raise ValueError("invalid learned decision tables")
    t=b[0];t.validate();w=n.shape[-1]
    s,n,d=certify(s,n,d);out=dict(status="pending",pivots=[],records=[],failure=None,calls=0,final=None,witness=None)
    if not presence(d.reshape(-1,w),t).all():
        out.update(status="zero_denominator");return out
    rank=0
    for col in range(3):
        nz=presence(n[:,col],t)
        mask=nz*(np.arange(3)>=rank)
        unit=mask*(compare_lanes(n[:,col],d[:,col],t)==1)
        row=int(select[tuple(mask)+tuple(unit)])
        out["pivots"].append((col,row))
        if row==3:
            if mask.any():out.update(status="pivot_refusal",failure=(col,"select",row));return out
            continue
        if not mask[row]:out.update(status="invalid_pivot",failure=(col,"select",row));return out
        if row!=rank:
            for r in (s,n,d):r[[rank,row]]=r[[row,rank]]
            out["records"].append((col,"swap",row,certify(s,n,d)))
        if not (unit[row] and s[rank,col]==0):
            # Divide all four cells by the exact chosen signed pivot.
            sr=np.stack((s[rank],np.repeat(s[rank,col],4)),axis=1)
            nr=np.stack((n[rank],np.repeat(n[rank,col:col+1],4,axis=0)),axis=1)
            dr=np.stack((d[rank],np.repeat(d[rank,col:col+1],4,axis=0)),axis=1)
            res,c,f,k=work_row(sr,nr,dr,((3,0,1),),b,ar);out["calls"]+=k
            if not(c==1).all():
                j=int(np.flatnonzero(c!=1)[0]);out.update(status=ERR[int(c[j])],failure=(col,"normalize",rank,j,int(f[j])));return out
            s[rank],n[rank],d[rank]=res
            out["records"].append((col,"normalize",rank,certify(s,n,d)))
        for k in range(3):
            if k==rank or not presence(n[k:k+1,col],t)[0]:continue
            s2=np.stack((s[k],np.repeat(s[k,col],4),s[rank]),axis=1)
            n2=np.stack((n[k],np.repeat(n[k,col:col+1],4,axis=0),n[rank]),axis=1)
            d2=np.stack((d[k],np.repeat(d[k,col:col+1],4,axis=0),d[rank]),axis=1)
            res,c,f,v=work_row(s2,n2,d2,((2,1,2),(1,0,3)),b,ar);out["calls"]+=v
            if not(c==1).all():
                j=int(np.flatnonzero(c!=1)[0]);out.update(status=ERR[int(c[j])],failure=(col,"eliminate",k,j,int(f[j])));return out
            s[k],n[k],d[k]=res
            out["records"].append((col,"eliminate",k,certify(s,n,d)))
        rank+=1
    nz=presence(n.reshape(-1,w),t).reshape(3,4)
    witness=np.flatnonzero((nz[:,:3].sum(1)==0)&(nz[:,3]==1))
    out.update(status=int(decide[rank,int(len(witness)>0)]),final=certify(s,n,d),witness=int(witness[0]) if len(witness) else None)
    return out

"""Typed learned fraction-free row operations, exact division only after elimination."""
import numpy as np

from adaptive_system_width import pad
from discrete_fraction_runtime import compare_lanes,divide,presence
from discrete_gcd_runtime import execute as gcd,subtract_lanes
from discrete_rational_runtime import add_bits,product_bits
from learned_gauss_three import ERR,certify,gauss,work_row


def cross_row(s,n,target,pivot,column,b,primitive):
    """Compute pivot*target - target_pivot*pivot in bounded transient integer space."""
    t,g,add,en=b;w=n.shape[-1]
    a,z=target,pivot
    left,left_o=product_bits(n[a],np.repeat(n[z,column:column+1],4,axis=0),add,en)
    right,right_o=product_bits(np.repeat(n[a,column:column+1],4,axis=0),n[z],add,en)
    sign1=(add[s[a],s[z,column],0]&1)
    sign2=(add[s[a,column],s[z],0]&1)^1
    eq=sign1==sign2
    order=compare_lanes(left,right,t)
    right_ge=order==0
    big=np.where(right_ge[:,None],right,left);little=np.where(right_ge[:,None],left,right)
    minus,bo=subtract_lanes(big,little,t.sub)
    more,co=add_bits(left,right,add)
    merged=np.where(eq[:,None],more,minus)
    sg=(np.where(eq|~right_ge,sign1,sign2)*presence(merged,t)).astype(np.uint8)
    factor=np.zeros(merged.shape[-1],dtype=np.uint8);factor[-1]=1
    receipt=dict(wide=merged.copy(),wide_sign=sg.copy(),factor=factor.copy(),divisions=0,gcds=0,product_passes=2)
    if left_o.any() or right_o.any() or np.where(eq,co,bo).any():return None,"transient_error",None,receipt
    # Leading zero trimming is a representation operation, not a numeric oracle.
    nz=np.where(merged.any(axis=0))[0]
    if len(nz) and primitive:
        trim=int(nz[0]);small=merged[:,trim:]
        v=small[:1]
        for i in range(1,4):
            v,ok,_=gcd(v,small[i:i+1],t);receipt["gcds"]+=1
            if ok[0]!=1 or not presence(v,t)[0] and presence(small[:i+1],t).any():
                return None,"gcd_error",None,receipt
        f=v[0];one=np.zeros_like(f);one[-1]=1
        if not np.array_equal(f,one):
            rr=np.repeat(v,4,axis=0)
            q,r,status,_=divide(small,rr,t,g)
            prod,o=product_bits(q,rr,add,en)
            receipt["divisions"]+=4;receipt["product_passes"]+=1
            if not (status==1).all() or presence(r,t).any() or o.any() or not np.array_equal(
                    prod,pad(small,prod.shape[-1])):
                return None,"division_error",None,receipt
            merged=pad(q,receipt["wide"].shape[-1])
            receipt["factor"]=pad(f,receipt["wide"].shape[-1])
    receipt["candidate"]=merged.copy()
    exceeded=presence(merged[:,:-w],t)
    if exceeded.any():return None,"overflow",int(np.flatnonzero(exceeded)[0]),receipt
    return (sg,merged[:,-w:]),"ok",None,receipt


def fraction_free(s,n,d,b,ar,select,decide,*,primitive=True,promote_to=None):
    if (n.ndim!=3 or n.shape[:2]!=(3,4) or n.shape!=d.shape or s.shape!=(3,4) or not 1<=n.shape[-1]<=30
            or any(x.dtype.kind not in "biu" or np.any((x!=0)&(x!=1)) for x in (s,n,d))):
        raise ValueError("expected bounded 3x4 registers")
    if select.shape!=(2,)*6 or decide.shape!=(4,2) or select.dtype.kind not in "iu" or decide.dtype.kind not in "iu" or np.any(
            (select<0)|(select>3)) or np.any((decide<0)|(decide>4)):
        raise ValueError("invalid learned decision tables")
    t=b[0];t.validate();w=n.shape[-1]
    cap=w if promote_to is None else promote_to
    if type(cap) is not int or not w<=cap<=30:raise ValueError("invalid promotion bound")
    one=np.zeros(w,dtype=np.uint8);one[-1]=1
    if not (d==one).all():
        return dict(branch="fractional",trace=gauss(s,n,d,b,ar,select,decide))
    s,n,d=certify(s,n,d)
    r=dict(status="pending",pivots=[],records=[],receipts=[],failure=None,calls=0,final=None,witness=None,promotions=[])
    ret=lambda:dict(branch="cross",trace=r)
    keep=[]
    for col in range(3):
        rank=len(keep)
        mask=presence(n[:,col],t)*(np.arange(3)>=rank)
        unit=mask*(compare_lanes(n[:,col],d[:,col],t)==1)
        j=int(select[tuple(mask)+tuple(unit)])
        r["pivots"].append((col,j))
        if j==3:
            if mask.any():r.update(status="pivot_refusal",failure=(col,"select",j));return ret()
            continue
        if not mask[j]:r.update(status="invalid_pivot",failure=(col,"select",j));return ret()
        if j!=rank:
            for a in (s,n,d):a[[rank,j]]=a[[j,rank]]
            r["records"].append((col,"swap",j,certify(s,n,d)))
        for k in range(3):
            if k==rank or not presence(n[k:k+1,col],t)[0]:continue
            v,reason,at,proof=cross_row(s,n,k,rank,col,b,primitive)
            r["receipts"].append((col,k,proof))
            r["calls"]+=proof["product_passes"]+proof["divisions"]+proof["gcds"]
            if reason=="overflow" and w<cap:
                r["promotions"].append(("cross",col,k,w,cap))
                n,d=pad(n,cap),pad(d,cap);w=cap
                candidate=proof["candidate"]
                if candidate.shape[-1]<w:candidate=pad(candidate,w)
                over=presence(candidate[:,:-w],t)
                if over.any():
                    r.update(status="overflow",failure=(col,"cross",k,int(np.flatnonzero(over)[0])))
                    return ret()
                v=(proof["wide_sign"],candidate[:,-w:]);reason="ok"
            if reason!="ok":r.update(status=reason,failure=(col,"cross",k,at));return ret()
            s[k],n[k]=v
            r["records"].append((col,"cross",k,certify(s,n,d)))
        keep.append(col)
    for k,col in enumerate(keep):
        if s[k,col]==0 and compare_lanes(n[k:k+1,col],d[k:k+1,col],t)[0]==1:continue
        def divide_row():
            sig=np.stack((s[k],np.repeat(s[k,col],4)),axis=1)
            num=np.stack((n[k],np.repeat(n[k,col:col+1],4,axis=0)),axis=1)
            den=np.stack((d[k],np.repeat(d[k,col:col+1],4,axis=0)),axis=1)
            return work_row(sig,num,den,((3,0,1),),b,ar)
        v,st,f,calls=divide_row();r["calls"]+=calls
        if w<cap and (st==-3).any() and ((st==1)|(st==-3)).all():
            r["promotions"].append(("normalize",col,k,w,cap))
            n,d=pad(n,cap),pad(d,cap);w=cap
            v,st,f,calls=divide_row();r["calls"]+=calls
        if not(st==1).all():
            q=int(np.flatnonzero(st!=1)[0]);r.update(status=ERR[int(st[q])],failure=(col,"normalize",k,q,int(f[q])));return ret()
        s[k],n[k],d[k]=v
        r["records"].append((col,"normalize",k,certify(s,n,d)))
    nz=presence(n.reshape(-1,w),t).reshape(3,4)
    witness=np.flatnonzero((nz[:,:3].sum(1)==0)&(nz[:,3]==1))
    r.update(status=int(decide[len(keep),int(len(witness)>0)]),final=certify(s,n,d),witness=int(witness[0]) if len(witness) else None)
    return ret()

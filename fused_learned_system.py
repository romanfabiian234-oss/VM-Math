"""Optional learned integer minor kernel: reduce a signed difference before storing it."""
import numpy as np

from discrete_fraction_runtime import compare_lanes,presence
from discrete_gcd_runtime import subtract_lanes
from discrete_linear_system import MINORS,finish_minors,jvp
from discrete_rational_runtime import add_bits,product_bits


def fused_minors(s,n,d,backend,ar,clf,piv):
    if (n.ndim!=2 or n.shape[0]!=6 or n.shape!=d.shape or s.shape!=(6,) or not 1<=n.shape[1]<=30
            or any(z.dtype.kind not in "biu" or np.any((z!=0)&(z!=1)) for z in (s,n,d))):
        raise ValueError("six typed rational registers required")
    if clf.shape!=(2,2,2,2,2) or piv.shape!=(2,2,2,2) or any(
        a.dtype.kind not in "iu" or np.any((a<0)|(a>3+(a is piv))) for a in (clf,piv)):
        raise ValueError("invalid learned gates")
    width=n.shape[1]
    one=np.zeros(width,dtype=np.uint8);one[-1]=1
    if not (d==one).all():
        return jvp(s,n,d,backend,ar,clf,piv)
    tabs,div,add,enable=backend;tabs.validate()
    q=np.asarray(MINORS)[:,:,1:]
    rr,carry=product_bits(n[q[:,:,0].ravel()],n[q[:,:,1].ravel()],add,enable)
    pm=rr.reshape(3,2,-1)
    bitsigns=(add[s[q[:,:,0]],s[q[:,:,1]],0]&1)
    # Difference of signed products: add the left product and the negated right product.
    aps,bps=pm[:,0],pm[:,1]
    flip=bitsigns[:,1]^1
    same=bitsigns[:,0]==flip
    cmp=compare_lanes(aps,bps,tabs)
    right=cmp==0
    l=np.where(right[:,None],bps,aps);r=np.where(right[:,None],aps,bps)
    minus,borrow=subtract_lanes(l,r,tabs.sub)
    plus,carry2=add_bits(aps,bps,add)
    out=np.where(same[:,None],plus,minus)
    sign=(np.where(same|~right,bitsigns[:,0],flip)*presence(out,tabs)).astype(np.uint8)
    overflow=presence(out[:,:-width],tabs)!=0
    invalid=carry.reshape(3,2).any(1)|np.where(same,carry2,borrow).astype(bool)
    wideone=np.zeros(pm.shape[2],dtype=np.uint8);wideone[-1]=1
    trace=[(k,i,int(bitsigns[i,k]*presence(pm[i,k:k+1],tabs)[0]),pm[i,k].copy(),wideone.copy())
           for k in (0,1) for i in range(3)]
    trace.extend((2,i,int(sign[i]),out[i,-width:].copy(),one.copy()) for i in range(3) if not (overflow[i] or invalid[i]))
    result=dict(stage="minors",status="pending",trace=trace,minors=None,pivot=None,value=None,fused=True)
    if np.any(overflow|invalid):
        i=int(np.flatnonzero(overflow|invalid)[0])
        result.update(status="arithmetic_error" if invalid[i] else "overflow",first_failure=[i,2])
        return result
    ms=(sign,out[:,-width:],np.repeat(one[None],3,axis=0))
    return finish_minors(s,n,d,backend,ar,clf,piv,ms,result)

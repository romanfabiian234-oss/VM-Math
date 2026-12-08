"""Run learned rational addition/subtraction on nonnegative binary input fractions."""
import numpy as np

from discrete_fraction_runtime import compare_lanes,presence,reduce
from discrete_gcd_runtime import subtract_lanes


def add_bits(a,b,cell):
    out=np.zeros_like(a);carry=np.zeros(len(a),dtype=np.uint8)
    for j in range(a.shape[1]-1,-1,-1):
        z=cell[a[:,j],b[:,j],carry]
        out[:,j]=z&1;carry=z>>1
    return out,carry


def product_bits(a,b,adder,enable):
    n,w=a.shape
    p=np.zeros((n,2*w+1),dtype=np.uint8)
    overflow=np.zeros(n,dtype=np.uint8)
    for j in range(w):
        partial=enable[a,b[:,w-j-1,None]]
        shifted=np.zeros_like(p)
        end=p.shape[1]-j
        shifted[:,end-w:end]=partial
        p,carry=add_bits(p,shifted,adder)
        overflow|=carry
    return p,overflow


def rational(n1,d1,n2,d2,operation,tables,gate,adder,enable,trace=False):
    all_values=(n1,d1,n2,d2)
    if any(not isinstance(z,np.ndarray) for z in all_values):
        raise ValueError("expected bit matrices")
    if n1.ndim!=2 or not 1<=len(n1)<=4096 or not 1<=n1.shape[1]<=30:
        raise ValueError("rational input width must be 1–30")
    if any(z.shape!=n1.shape or z.dtype.kind not in "biu" or ((z!=0)&(z!=1)).any() for z in all_values):
        raise ValueError("malformed binary operands")
    if operation.shape!=(len(n1),) or operation.dtype.kind not in "biu" or ((operation!=0)&(operation!=1)).any():
        raise ValueError("operation must be trained-routed add=0 or subtract=1")
    if adder.shape!=(2,2,2) or adder.dtype.kind not in "iu" or ((adder<0)|(adder>3)).any():
        raise ValueError("invalid carry cell")
    if enable.shape!=(2,2) or enable.dtype.kind not in "iu" or ((enable<0)|(enable>1)).any():
        raise ValueError("invalid partial product cell")
    tables.validate()
    n1,d1,n2,d2=(x.astype(np.uint8,copy=False) for x in all_values)
    l,c1=product_bits(n1,d2,adder,enable)
    r,c2=product_bits(n2,d1,adder,enable)
    den,c3=product_bits(d1,d2,adder,enable)
    summed,carry=add_bits(l,r,adder)
    order=compare_lanes(l,r,tables)
    reverse=order==0
    x=np.where(reverse[:,None],r,l)
    y=np.where(reverse[:,None],l,r)
    diff,borrow=subtract_lanes(x,y,tables.sub)
    operation=operation.astype(bool,copy=False)
    top=np.where(operation[:,None],diff,summed)
    num,dn,status,inner=reduce(top,den,tables,gate,trace=trace)
    legal=(presence(d1,tables)==1)&(presence(d2,tables)==1)
    invalid=(c1|c2|c3|np.where(operation,borrow,carry))!=0
    status=np.where(~legal,-1,np.where(invalid|(status!=1),-2,1))
    sign=operation&reverse&(presence(num,tables)==1)&(status==1)
    num[status!=1]=0;dn[status!=1]=0
    diagnostics=dict(cross_left=l,cross_right=r,common_den=den,unreduced_abs_num=top,inner=inner) if trace else None
    return sign,num,dn,status,diagnostics

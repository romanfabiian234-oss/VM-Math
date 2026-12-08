"""Interpret typed affine expression graphs using a learned semantic transition gate."""
import numpy as np

from discrete_fraction_runtime import presence
from four_op_register_runtime import execute

ADD,SUB,MUL_LEFT_CONSTANT,MUL_RIGHT_CONSTANT,DIV_CONSTANT,NONLINEAR,VARIABLE_DIVISOR,ZERO_DIVISOR=range(8)
# Registers 0/1 are left coefficient/constant; 2/3 are right.
PLANS=(
    ((0,0,2),(0,1,3)),((1,0,2),(1,1,3)),
    ((2,1,2),(2,1,3)),((2,0,3),(2,1,3)),
    ((3,0,3),(3,1,3)),
)
REASONS={NONLINEAR:"nonlinear_product",VARIABLE_DIVISOR:"variable_divisor",ZERO_DIVISOR:"zero_divisor"}


def run_tree(tags,s,n,d,nodes,backend,arith,table):
    if s.ndim!=1 or n.ndim!=2 or len(n)!=len(s) or tags.shape!=s.shape or d.shape!=n.shape or not(1<=n.shape[1]<=30):
        raise ValueError("malformed leaves")
    if any(t.dtype.kind not in "biu" or np.any((t!=0)&(t!=1)) for t in (tags,s,n,d)):
        raise ValueError("leaves must be bits")
    if not 1<=len(s)<=32 or len(nodes)>30:
        raise ValueError("tree scope exceeded")
    if table.shape!=(4,2,2,2) or table.dtype.kind not in "iu" or np.any((table<0)|(table>7)):
        raise ValueError("invalid route table")
    tables=backend[0]; tables.validate()
    w=n.shape[1];zero=np.zeros(w,dtype=np.uint8);one=zero.copy();one[-1]=1
    v=[]
    for i,tag in enumerate(tags):
        if tag:
            sv=np.asarray([0,0],dtype=np.uint8)
            nv=np.stack((one,zero)); dv=np.stack((one,one))
        else:
            if not presence(d[i:i+1].astype(np.uint8),tables)[0]:
                return dict(status="zero_input_denominator",node=i,records=[],value=None)
            sv=np.asarray([0,s[i]],dtype=np.uint8)
            nv=np.stack((zero,n[i]));dv=np.stack((one,d[i]))
        v.append((sv,nv,dv))
    records=[]
    for idx,desc in enumerate(nodes):
        op,l,r=desc
        if not (0<=op<4 and 0<=l<len(v) and 0<=r<len(v)):
            return dict(status="invalid_node",node=idx,records=records,value=None)
        s0,n0,d0=v[l];s1,n1,d1=v[r]
        a=presence(n0[:1],tables)[0];b=presence(n1[:1],tables)[0]
        nonzero=presence(n1[1:2],tables)[0]
        chosen=int(table[op,a,b,nonzero])
        if chosen in REASONS:
            return dict(status=REASONS[chosen],node=idx,records=records,value=None)
        inp=tuple(np.repeat(np.concatenate((x,y))[None],2,axis=0) for x,y in ((s0,s1),(n0,n1),(d0,d1)))
        sg,x,y,status,_,_=execute(*inp,np.asarray(PLANS[chosen],dtype=np.int16)[:,None,:],backend,arith)
        if not (status==1).all():
            return dict(status=("overflow" if (status==-3).any() else "internal"),node=idx,records=records,value=None)
        item=(sg,x,y)
        v.append(item);records.append((chosen,item))
    return dict(status="ok",node=None,records=records,value=v[-1])

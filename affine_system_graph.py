"""Experimental 2D affine DAGs using the learned gate before typed system execution."""
import numpy as np

from affine_tree_runtime import (ADD,SUB,MUL_LEFT_CONSTANT,MUL_RIGHT_CONSTANT,DIV_CONSTANT,REASONS)
from discrete_fraction_runtime import presence
from discrete_linear_system import do,jvp,records

# Per operand, slots are coefficient in x, coefficient in y, constant.
PLANS=(
 tuple((0,i,i+3) for i in range(3)),
 tuple((1,i,i+3) for i in range(3)),
 tuple((2,2,i+3) for i in range(3)),
 tuple((2,i,5) for i in range(3)),
 tuple((3,i,5) for i in range(3)),
)


def reduce_graph(tags,sg,n,d,nodes,backend,ar,gate):
    if tags.ndim!=1 or tags.shape!=sg.shape or len(n)!=len(tags) or n.ndim!=2 or d.shape!=n.shape:
        raise ValueError("bad leaves")
    if not(1<=n.shape[1]<=30 and 1<=len(n)<=30 and len(nodes)<=31) or any(
        a.dtype.kind not in "biu" for a in (tags,sg,n,d)) or np.any((tags<0)|(tags>2)) or any(
        np.any((a<0)|(a>1)) for a in (sg,n,d)):
        raise ValueError("leaf bounds")
    if gate.shape!=(4,2,2,2) or gate.dtype.kind not in "iu" or np.any((gate<0)|(gate>7)):
        raise ValueError("gate shape")
    t=backend[0];t.validate();w=n.shape[1]
    one=np.zeros(w,dtype=np.uint8);one[-1]=1
    zero=np.zeros(w,dtype=np.uint8);table=[];trace=[]
    for i,v in enumerate(tags):
        if v:
            num=np.zeros((3,w),dtype=np.uint8);num[int(v)-1]=one
            item=(np.zeros(3,dtype=np.uint8),num,np.stack((one,one,one)))
        else:
            if not presence(d[i:i+1],t)[0]:
                return dict(status="zero_input_denominator",node=i,trace=trace,result=None)
            item=(np.asarray((0,0,sg[i]),dtype=np.uint8),np.stack((zero,zero,n[i])),np.stack((one,one,d[i])))
        table.append(item)
    for i,(op,l,r) in enumerate(nodes):
        if not (0<=op<4 and 0<=l<len(table) and 0<=r<len(table)):
            return dict(status="invalid_node",node=i,trace=trace,result=None)
        lhs,rhs=table[l],table[r]
        a,b=(int(bool(presence(z[1][:2],t).any())) for z in (lhs,rhs))
        nr=presence(rhs[1][2:3],t)[0];chosen=int(gate[op,a,b,nr])
        if chosen in REASONS:return dict(status=REASONS[chosen],node=i,trace=trace,result=None)
        q,st,_,_=do(*(np.concatenate(p) for p in zip(lhs,rhs)),PLANS[chosen],backend,ar)
        if not (st==1).all():
            return dict(status="overflow" if (st==-3).any() else "arithmetic_error",node=i,trace=trace,result=None)
        table.append(q);trace.append((chosen,q))
    return dict(status="ok",node=None,trace=trace,result=table[-1])


def system_graph(eqs,backend,ar,gate,classify,pivot):
    if len(eqs)!=2 or any(len(r)!=2 for r in eqs):
        raise ValueError("two equations with two sides required")
    all_graphs=[];rows=[];row_trace=[]
    labels=("left","right")
    for i,eq in enumerate(eqs):
        p=[]
        for j,g in enumerate(eq):
            rr=reduce_graph(*g,backend,ar,gate);all_graphs.append(rr)
            if rr["status"]!="ok":
                return dict(stage=(i,labels[j]),status=rr["status"],graphs=tuple(all_graphs),rows=tuple(row_trace),system=None)
            p.append(rr["result"])
        if p[0][1].shape[1]!=p[1][1].shape[1]:raise ValueError("row width")
        ans,code,_,tr=do(*(np.concatenate(z) for z in zip(*p)),[(1,0,3),(1,1,4),(1,5,2)],backend,ar)
        row_trace.append(records(tr))
        if not (code==1).all():
            return dict(stage=(i,"residual"),status="overflow" if (code==-3).any() else "arithmetic_error",
                        graphs=tuple(all_graphs),rows=tuple(row_trace),system=None)
        rows.append(ans)
    a,b=rows
    if a[1].shape[1]!=b[1].shape[1]:raise ValueError("system width")
    z=jvp(*(np.concatenate(v) for v in zip(a,b)),backend,ar,classify,pivot)
    return dict(stage="system",status=z["status"],graphs=tuple(all_graphs),rows=tuple(row_trace),system=z)

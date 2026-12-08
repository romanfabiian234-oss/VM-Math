"""Compose the learned GCD, comparator and subtractor to reduce positive fractions."""
import numpy as np

from discrete_gcd_runtime import execute,subtract_lanes


def presence(x,tables):
    present=np.zeros(len(x),dtype=np.uint8)
    for j in range(x.shape[1]):
        present=tables.seen[present,x[:,j]]
    return present


def compare_lanes(x,y,tables):
    relation=np.ones(len(x),dtype=np.uint8)
    for j in range(x.shape[1]):
        relation=tables.cmp[relation,x[:,j],y[:,j]]
    return relation


def divide(n,d,tables,gate,trace=False):
    if not isinstance(n,np.ndarray) or not isinstance(d,np.ndarray) or n.shape!=d.shape or n.ndim!=2 or not 1<=n.shape[1]<=64 or not 1<=len(n)<=65536:
        raise ValueError("two aligned nonnegative bit matrices required")
    if gate.shape!=(3,2) or gate.dtype.kind not in "iu" or ((gate<0)|(gate>2)).any():
        raise ValueError("unknown division route")
    if n.dtype.kind not in "biu" or d.dtype.kind not in "biu" or np.any((n!=0)&(n!=1)) or np.any((d!=0)&(d!=1)):
        raise ValueError("inputs must contain bits")
    n=n.astype(np.uint8,copy=False);d=d.astype(np.uint8,copy=False)
    present=presence(d,tables)
    quotient=np.zeros_like(n,dtype=np.uint8)
    work=np.zeros((len(n),n.shape[1]+1),dtype=np.uint8)
    divisor=np.pad(d.astype(np.uint8),((0,0),(1,0)))
    status=np.ones(len(n),dtype=np.int8)
    records=[]
    for j in range(n.shape[1]):
        work=np.column_stack((work[:,1:],n[:,j]))
        rel=compare_lanes(work,divisor,tables)
        decision=gate[rel,present]
        ids=(decision==1)&(status==1)
        if trace:records.append((work.copy(),rel.copy(),decision.copy()))
        if ids.any():
            new,borrow=subtract_lanes(work[ids],divisor[ids],tables.sub)
            work[ids]=new
            rows=np.flatnonzero(ids)
            status[rows[borrow!=0]]=-2
        quotient[ids,j]=1
        status[decision==2]=-1
    return quotient,work[:,1:].copy(),status,records


def reduce(n,d,tables,gate,trace=False):
    common,term,gcd_trace=execute(n,d,tables,trace=trace)
    qn,rn,ok_n,tr_n=divide(n,common,tables,gate,trace=trace)
    qd,rd,ok_d,tr_d=divide(d,common,tables,gate,trace=trace)
    present=presence(d.astype(np.uint8,copy=False),tables)
    status=np.where(present==0,-1,
             np.where((term==1)&(ok_n==1)&(ok_d==1)&(presence(rn,tables)==0)&(presence(rd,tables)==0),1,-2))
    qn[status!=1]=0;qd[status!=1]=0
    return qn,qd,status,(gcd_trace,tr_n,tr_d)

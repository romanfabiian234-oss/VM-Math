"""Opt-in neural/rational certificate for a bounded, typed two-variable system."""
import numpy as np

from discrete_fraction_runtime import presence
from four_op_register_runtime import execute

UNIQUE,NONE,LINE,PLANE=range(4)
# Columns: a,b,c,d,e,f, representing a*x+b*y=c and d*x+e*y=f.
MINORS=(((2,0,4),(2,1,3)),((2,2,4),(2,1,5)),((2,0,5),(2,2,3)))
REASONS={-1:"zero_denominator",-2:"invalid_plan",-3:"overflow",-4:"arithmetic_error",-5:"division_by_zero"}


def do(s,n,d,plans,backend,ar):
    k=len(plans)
    ins=np.asarray(plans,dtype=np.int16)
    ins=ins[:,None,:] if ins.ndim==2 else ins
    sig,p,q,status,failed,log=execute(*[np.repeat(x[None],k,axis=0) for x in (s,n,d)],ins,backend,ar,trace=True)
    return (sig,p,q),status,failed,log


def records(log):
    return [(int(step),int(i),int(v),a.copy(),b.copy()) for step,lanes,p,q,sg,_ in log
            for i,v,a,b in zip(lanes,sg,p,q)]


def jvp(s,n,d,backend,ar,classify,pivot):
    if n.ndim!=2 or n.shape[0]!=6 or n.shape!=d.shape or s.shape!=(6,) or not 1<=n.shape[1]<=30:
        raise ValueError("six typed rational coefficients required")
    if classify.shape!=(2,2,2,2,2) or pivot.shape!=(2,2,2,2) or any(
        a.dtype.kind not in "iu" or np.any((a<0)|(a>3+(a is pivot))) for a in (classify,pivot)):
        raise ValueError("invalid learned gates")
    t=backend[0];t.validate()
    p=np.asarray(MINORS)
    ms,sc,failed,trace=do(s,n,d,np.concatenate((p,np.repeat([[[1,6,7]]],len(p),axis=0)),axis=1),backend,ar)
    result=dict(stage="minors",status="pending",trace=records(trace),minors=None,pivot=None,value=None)
    if not (sc==1).all():
        lane=int(np.flatnonzero(sc!=1)[0]);result.update(status=REASONS[int(sc[lane])],first_failure=[lane,int(failed[lane])]);return result
    return finish_minors(s,n,d,backend,ar,classify,pivot,ms,result)

def finish_minors(s,n,d,backend,ar,classify,pivot,ms,result):
    t=backend[0]; S=[0,1,3,4]
    active=presence(n[S],t);right=presence(n[[2,5]],t)
    result["minors"]=ms
    nz=presence(ms[1],t)
    branch=int(classify[nz[0],nz[1],nz[2],int(active.any()),int(right.any())])
    result["stage"]="terminal";result["status"]=branch
    if branch==UNIQUE:
        val,st,f,logs=do(*ms,[(3,1,0),(3,2,0)],backend,ar)
        result["terminal_trace"]=records(logs)
        if (st==1).all():result["value"]=val
        else:
            lane=int(np.flatnonzero(st!=1)[0]);result.update(status=REASONS[int(st[lane])],first_failure=[lane,int(f[lane])])
    if branch==LINE:
        r=int(pivot[tuple(active)])
        if r==4 or not active[r]:
            result["status"]="invalid_pivot";return result
        i=S[r];base=0 if r<2 else 3
        other=base+1 if i==base else base
        val,st,f,logs=do(s,n,d,[(3,other,i),(3,base+2,i)],backend,ar)
        result["terminal_trace"]=records(logs);result["pivot"]=r
        if (st==1).all():result["value"]=val
        else:
            lane=int(np.flatnonzero(st!=1)[0]);result.update(status=REASONS[int(st[lane])],first_failure=[lane,int(f[lane])])
    return result

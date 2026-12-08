"""Meet-in-the-middle search over a fixed two-step catalogue using learned arithmetic."""
from itertools import combinations,permutations

import numpy as np

from discrete_fraction_runtime import presence
from four_op_register_runtime import execute

FIRST=tuple((op,l,r) for op in range(4) for l,r in
            (combinations(range(3),2) if op in (0,2) else permutations(range(3),2)))
SECOND=tuple((op,l,r) for op in range(4) for i in range(3) for l,r in
             ([(3,i)] if op in (0,2) else [(3,i),(i,3)]))


def inverse(spec):
    op,l,r=spec
    if op==0:return (1,3,r)
    if op==1:return (0,3,r) if l==3 else (1,l,3)
    if op==2:return (3,3,r)
    if op==3:return (2,3,r) if l==3 else (3,l,3)
    raise ValueError("unknown registered operation")


BACK=tuple(map(inverse,SECOND))


def key(s,a,b):
    return (int(s),a.tobytes(),b.tobytes())


def search(s,n,d,backend,routes):
    if not all(isinstance(z,np.ndarray) for z in (s,n,d)):
        raise ValueError("expected aligned batched bit arrays")
    if n.ndim!=3 or n.shape[1]!=4 or s.shape!=n.shape[:2] or d.shape!=n.shape or not (1<=n.shape[0]<=200 and 1<=n.shape[2]<=30):
        raise ValueError("need three inputs and a goal, width 1–30")
    if any(a.dtype.kind not in "biu" or np.any((a!=0)&(a!=1)) for a in (s,n,d)):
        raise ValueError("not bits")
    s=s.astype(np.uint8,copy=False);n=n.astype(np.uint8,copy=False);d=d.astype(np.uint8,copy=False)
    tables=backend[0]
    tables.validate()
    width=n.shape[2];count=len(n)
    viable=(presence(n.reshape(-1,width),tables)&presence(d.reshape(-1,width),tables)).reshape(count,4).all(1)
    entries=[dict(status="outside_nonzero_scope",checked_instructions=0,plan=None) for _ in range(count)]
    active=np.flatnonzero(viable)
    if not len(active):return entries
    def fan(op):
        k=len(op)
        arrays=[np.repeat(v[active],k,axis=0) for v in (s,n,d)]
        specs=np.tile(np.asarray(op,dtype=np.int16)[None,:,None,:],(len(active),1,1,1)).reshape(-1,1,3)
        a0,a1,a2,st,_,_=execute(*arrays,specs,backend,routes)
        return a0.reshape(-1,k),a1.reshape(-1,k,width),a2.reshape(-1,k,width),st.reshape(-1,k)
    p,u,v,p_status=fan(FIRST);q,x,y,q_status=fan(BACK)
    selected=[]
    for i,k in enumerate(active):
        target=key(s[k,3],n[k,3],d[k,3])
        item=dict(status="no_match",checked_instructions=len(FIRST)+len(BACK),plan=None)
        entries[k]=item
        vals={}
        for a in range(len(FIRST)):
            if p_status[i,a]!=1:continue
            sig=key(p[i,a],u[i,a],v[i,a])
            if sig==target:item["status"]="already_one_step";break
            vals.setdefault(sig,a)
        else:
            hits=[]
            for a in range(len(BACK)):
                if q_status[i,a]!=1:continue
                sig=key(q[i,a],x[i,a],y[i,a])
                if sig in vals:hits.append((vals[sig],a))
            if hits:
                z=min(hits)
                selected.append((int(k),z,(FIRST[z[0]],SECOND[z[1]])))
    if selected:
        who=[k for k,*_ in selected]
        st,a,b,code,_,_=execute(s[who,:3],n[who,:3],d[who,:3],
                               np.asarray([plan for _,_,plan in selected],dtype=np.int16),backend,routes)
        for i,(k,z,steps) in enumerate(selected):
            match=code[i]==1 and key(st[i],a[i],b[i])==key(s[k,3],n[k,3],d[k,3])
            rec=entries[k];rec["checked_instructions"]+=2
            rec["status"]="verified" if match else "verification_failed"
            rec["plan"]=steps if match else None
    return entries

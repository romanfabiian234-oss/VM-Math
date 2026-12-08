"""Three-step, fixed-catalogue search on the learned four-op execution stack."""
import numpy as np

from discrete_fraction_runtime import presence
from four_op_register_runtime import execute
from rational_bidir_search import FIRST,SECOND,BACK,key

LAST=tuple((op,4 if a==3 else a,4 if b==3 else b) for op,a,b in SECOND)


def one_step(sign,num,den,plans,backend,routes):
    parts=[[],[],[],[]]
    for off in range(0,len(plans),1024):
        sl=slice(off,off+1024)
        s,n,d,code,_,_=execute(sign[sl],num[sl],den[sl],plans[sl,None,:],backend,routes)
        for out,v in zip(parts,(s,n,d,code)):out.append(v)
    return tuple(np.concatenate(v) for v in parts)


def search3(s,n,d,backend,routes):
    if not all(isinstance(z,np.ndarray) and z.dtype.kind in "biu" and not np.any((z!=0)&(z!=1)) for z in (s,n,d)):
        raise ValueError("need only bit arrays")
    if n.ndim!=3 or n.shape[1]!=4 or s.shape!=n.shape[:2] or d.shape!=n.shape or not(1<=n.shape[0]<=128 and 1<=n.shape[2]<=30):
        raise ValueError("expect up to 128 puzzles with 3 input registers and a goal")
    s=s.astype(np.uint8,copy=False);n=n.astype(np.uint8,copy=False);d=d.astype(np.uint8,copy=False)
    batch,_,w=n.shape;tables=backend[0];tables.validate()
    keep=(presence(n.reshape(-1,w),tables)&presence(d.reshape(-1,w),tables)).reshape(batch,4).all(1)
    out=[dict(status="outside_nonzero_scope",plan=None,attempted_instructions=0) for _ in range(batch)]
    ids=[]
    for i in np.flatnonzero(keep):
        if any(key(s[i,3],n[i,3],d[i,3])==key(s[i,j],n[i,j],d[i,j]) for j in range(3)):
            out[i]["status"]="already_shorter"
        else:ids.append(i)
    ids=np.asarray(ids,dtype=np.int64)
    if not len(ids):return out

    def fan(ops):
        nops=len(ops);src=np.repeat(ids,nops)
        p=np.tile(np.asarray(ops,dtype=np.int16),(len(ids),1))
        z=one_step(s[src],n[src],d[src],p,backend,routes)
        return tuple(k.reshape((len(ids),nops,*k.shape[1:])) for k in z)

    aa,ab,ac,aok=fan(FIRST)
    ba,bb,bc,bok=fan(BACK)
    targets={int(ix):key(s[ix,3],n[ix,3],d[ix,3]) for ix in ids}
    desired={};frontier=[]
    for j,i in enumerate(ids):
        i=int(i)
        re=out[i]=dict(status="no_match",plan=None,attempted_instructions=len(FIRST)+len(BACK))
        desired[i]={}
        for b in range(len(BACK)):
            if bok[j,b]==1:
                desired[i].setdefault(key(ba[j,b],bb[j,b],bc[j,b]),b)
        pos={}
        for k in range(len(FIRST)):
            if aok[j,k]!=1:continue
            a=key(aa[j,k],ab[j,k],ac[j,k])
            if a==targets[i]:re["status"]="already_shorter";break
            pos.setdefault(a,k)
        else:
            frontier.extend((i,j,k) for k in pos.values())
    if not frontier:return out

    m=len(SECOND);mid=[]
    for k,j,i in frontier:
        mid.append((np.append(s[k,:3],aa[j,i]),
                    np.vstack((n[k,:3],ab[j,i])),
                    np.vstack((d[k,:3],ac[j,i]))))
        out[k]["attempted_instructions"]+=m
    ar=tuple(np.repeat(np.stack([p[j] for p in mid]),m,axis=0) for j in range(3))
    plan=np.tile(np.asarray(SECOND,dtype=np.int16),(len(mid),1))
    v,z,dn,q=one_step(*ar,plan,backend,routes)
    candidate={}
    for idx,(k,j,f) in enumerate(frontier):
        for p in range(m):
            at=idx*m+p
            if q[at]!=1:continue
            k0=key(v[at],z[at],dn[at])
            if k0==targets[k]:
                out[k]["status"]="already_shorter"
            if k0 in desired[k]:
                item=(f,p,desired[k][k0])
                if k not in candidate or item<candidate[k]:candidate[k]=item
    selected=[(k,(FIRST[a],SECOND[b],LAST[c])) for k,(a,b,c) in sorted(candidate.items())
              if out[k]["status"]!="already_shorter"]
    if selected:
        ii=[k for k,_ in selected]
        answer,top,den,code,_,_=execute(s[ii,:3],n[ii,:3],d[ii,:3],
                         np.asarray([p for _,p in selected],dtype=np.int16),backend,routes)
        for j,(k,plan) in enumerate(selected):
            v=out[k]
            v["attempted_instructions"]+=3
            ok=code[j]==1 and key(answer[j],top[j],den[j])==targets[k]
            v["status"]="verified" if ok else "verification_failed"
            v["plan"]=plan if ok else None
    return out

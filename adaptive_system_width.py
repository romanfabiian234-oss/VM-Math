"""Width promotion for the learned minor route; replays only writes not certified."""
import numpy as np

from discrete_linear_system import MINORS,REASONS,do,finish_minors,jvp,records

PLANS=tuple(l+((1,6,7),) for l in MINORS)


def pad(arr,bits):
    if bits<arr.shape[-1]:raise ValueError("cannot truncate certificates")
    return np.pad(arr,((0,0),)*(arr.ndim-1)+((bits-arr.shape[-1],0),))


def _canon(r,w):
    return [(step,idx,s,pad(a,w),pad(b,w)) for step,idx,s,a,b in r]


def from_trace(s,n,d,backend,ar,clf,pv,prior):
    """Consume only verified, contiguous writes from an earlier attempt of same input."""
    w=n.shape[-1];tr=_canon(prior,w)
    count=[0,0,0];cache=[[],[],[]]
    for step,idx,g,a,b in tr:
        if idx not in (0,1,2) or step!=count[idx] or not 0<=step<=2:
            raise ValueError("noncontiguous internal trace")
        cache[idx].append((g,a,b));count[idx]+=1
    values=[];errors={};calls=0
    for lane,c in enumerate(count):
        if c==3:
            values.append(cache[lane][-1]);continue
        pre=cache[lane]
        sq,nq,dq=(s,n,d)
        if pre:
            xs,xa,xb=zip(*pre)
            sq=np.concatenate((s,np.asarray(xs,dtype=np.uint8)))
            nq=np.concatenate((n,np.stack(xa)));dq=np.concatenate((d,np.stack(xb)))
        v,st,f,l=do(sq,nq,dq,[PLANS[lane][c:]],backend,ar)
        new=[(i+c,lane,z,p,q) for i,_,z,p,q in records(l)]
        tr.extend(new);calls+=len(new)+int(st[0]!=1)
        if st[0]!=1:errors[lane]=int(st[0]),int(f[0])+c
        values.append((v[0][0],v[1][0],v[2][0]))
    tr.sort(key=lambda a:(a[0],a[1]))
    r=dict(stage="minors",status="pending",trace=tr,minors=None,pivot=None,value=None)
    if errors:
        lane=min(errors);status,step=errors[lane]
        r.update(status=REASONS[status],first_failure=[lane,step])
    else:
        ms=tuple(np.stack(a) for a in zip(*values))
        finish_minors(s,n,d,backend,ar,clf,pv,ms,r)
    return r,calls,sum(count)


def adaptive(s,n,d,b,ar,clf,pv,*,initial=16,limit=24,reuse=False):
    if n.shape[-1]!=16 or d.shape!=n.shape or not 16<=initial<=limit<=30:
        raise ValueError("invalid width policy/literal contract")
    n1,d1=pad(n,initial),pad(d,initial)
    r=jvp(s,n1,d1,b,ar,clf,pv)
    first=(initial,r["stage"],r["status"])
    attempts=[first]
    def minor_calls(q):
        # All successful writes plus at most one failed write per active lane.
        if q["stage"]!="minors":return 9
        if q["status"]=="zero_denominator":return 0
        return len(q["trace"])+sum(not any(k==2 and i==j for k,i,*_ in q["trace"]) for j in range(3))
    calls=minor_calls(r);hit=0
    if initial!=limit and r["status"]=="overflow":
        n2,d2=pad(n,limit),pad(d,limit)
        if reuse:
            r,second,hit=from_trace(s,n2,d2,b,ar,clf,pv,r["trace"])
        else:
            r=jvp(s,n2,d2,b,ar,clf,pv);second=minor_calls(r)
        calls+=second
        attempts.append((limit,r["stage"],r["status"]))
    return dict(result=r,attempts=attempts,minor_calls=calls,reused_writes=hit)

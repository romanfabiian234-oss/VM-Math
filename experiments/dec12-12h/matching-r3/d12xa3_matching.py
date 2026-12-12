"""Exact ascending-ID MAP for supplied additive binary64 scores.

No calibration, partition, inference from language, or automatic score normalization.
The timing and ported DP comparisons are separate from this module.
"""
import math

def options(x,steps,z):
    """Strict tuples; exact integer observations, finite float scores, explicit signs."""
    if (type(x) is not tuple or not 3<=len(x)<=6 or
        any(type(a)is not int or not 0<=a<=999999 for a in x)):
        raise ValueError('physical vector')
    if type(steps)is not tuple or not 1<=len(steps)<=16:raise ValueError('steps')
    n=len(x);m=len(steps)
    if (type(z)is not tuple or len(z)!=2*m or
        any(type(row)is not tuple or len(row)!=n+m-1 or
            any(type(a)is not float or not math.isfinite(a)for a in row) for row in z)):
        raise ValueError('finite binary64 score matrix')
    groups={}
    for j,v in enumerate(x):groups.setdefault(v,[]).append(j)
    avail=[]
    for t,row in enumerate(steps):
        if type(row)is not tuple or len(row)!=4 or any(type(a)is not int or not 0<=a<2**128 for a in row):
            raise ValueError('observations')
        a,k,b,c=row
        if k not in (0,1,2,3) or (a+b if k==0 else a-b if k==1 else a*b if k==2 else
            a//b if b and a%b==0 else None)!=c:
            raise ValueError('arithmetic')
        for val in (a,b):
            if val not in groups:raise ValueError('no origin')
            avail.append(tuple(groups[val]))
        groups.setdefault(c,[]).append(n+t)
    return tuple(avail)

def _cost(z,o,n):
    # Exact common dyadic scale. A base B digit depends only on the selected ID.
    # Lower W bits never carry into the real-score part of any complete assignment.
    e=len(o);s=len(z[0]);k=(s-1).bit_length();W=e*k
    frac=[[(j,*row[j].as_integer_ratio())for j in opts]for row,opts in zip(z,o)]
    scale=max(d for row in frac for j,a,d in row).bit_length()
    gains=[]
    best=0
    for t,row in enumerate(frac):
        scores=[(j,(a<<(scale-d.bit_length()+W))+((s-1-j)<<((e-1-t)*k)))for j,a,d in row]
        maximum=max(v for j,v in scores)
        best+=maximum
        gains.append(tuple((j-n,maximum-v)for j,v in scores if j>=n))
    return best,gains,s,k

def _unpack(value,e,s,k):
    return tuple(s-1-((value>>(k*t))&((1<<k)-1)) for t in reversed(range(e)))

def _matrix(gains,r):
    # Sum of every present edge regret bounds every feasible matching above.
    never=1+sum(a for row in gains for _,a in row)
    costs=[[never]*len(gains)for _ in range(r)]
    for t,row in enumerate(gains):
        for j,a in row:costs[j][t]=a
    return costs,never

def _hungarian(cost):
    # Minimum-weight rectangular assignment, primal-dual shortest augmentations.
    r=len(cost)
    if not r:return (),(),()
    e=len(cost[0]);u=[0]*(r+1);v=[0]*(e+1);p=[0]*(e+1)
    for i in range(1,r+1):
        p[0]=i;j=0
        seen=[False]*(e+1);d=[None]*(e+1);parent=[0]*(e+1)
        while True:
            seen[j]=True
            row=cost[p[j]-1];a=u[p[j]]
            delta=None;head=0
            for col in range(1,e+1):
                if seen[col]:continue
                alt=row[col-1]-a-v[col]
                if d[col] is None or alt<d[col]:
                    d[col]=alt;parent[col]=j
                if delta is None or d[col]<delta:
                    delta=d[col];head=col
            for col in range(e+1):
                if seen[col]:
                    u[p[col]]+=delta;v[col]-=delta
                else:d[col]-=delta
            j=head
            if not p[j]:break
        while j:
            p[j]=p[parent[j]];j=parent[j]
    match=[-1]*r
    for col,i in enumerate(p[1:]):
        if i:match[i-1]=col
    return tuple(match),tuple(u[1:]),tuple(v[1:])

def action(x,steps,z,*,certificate=False):
    if type(certificate)is not bool:raise ValueError('certificate')
    o=options(x,steps,z)
    n=len(x);r=len(steps)-1
    top,gains,s,k=_cost(z,o,n)
    c,never=_matrix(gains,r)
    rows,u,v=_hungarian(c)
    regret=sum(row[j]for row,j in zip(c,rows))
    if regret>=never:raise ValueError('no connected graph')
    g=_unpack(top-regret,len(o),s,k)
    return (g,(rows,u,v)) if certificate else g

def exact_dp(x,steps,z):
    """Scalar integer bitmask comparator: same dyadic and lexicographic contract.
    Time O(m^2 2^m) in worst case, capped for this audit only."""
    o=options(x,steps,z);n=len(x);r=len(steps)-1
    if r>=10:raise ValueError('benchmark DP limit')
    top,gains,s,k=_cost(z,o,n)
    # Distinct representatives: leave a site open, or assign one not-yet-covered ID.
    dp={0:0}
    for row in gains:
        if not row:continue
        nxt=dp.copy()
        for j,a in row:
            bit=1<<j
            for mask,d in dp.items():
                if mask&bit:continue
                key=mask|bit;v=d+a
                if key not in nxt or v<nxt[key]:nxt[key]=v
        dp=nxt
    final=(1<<r)-1
    if final not in dp:raise ValueError('no connected graph')
    return _unpack(top-dp[final],len(o),s,k)

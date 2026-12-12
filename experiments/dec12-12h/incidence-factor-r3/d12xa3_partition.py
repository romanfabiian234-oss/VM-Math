"""Connected DAG Gibbs model. Exact discrete recurrences evaluated in binary64."""
from functools import lru_cache
from pathlib import Path
import argparse,hashlib,json,itertools,math,sys,time
import numpy as np

@lru_cache(None)
def destinations(n,m,mode):
    if type(n)!=int or type(m)!=int or not (3<=n<=6 and 1<=m<=6):
        raise ValueError('shape')
    d={'connected':1<<(m-1),'count':m,'local':1}[mode]
    state=np.arange(d)
    dest=np.stack([state if j<n or mode=='local' else
        np.minimum(state+1,d-1) if mode=='count' else state|(1<<(j-n)) for j in range(n+m-1)])
    k=np.eye(d)[dest].reshape(len(dest),-1)
    return dest,k

def check(z,ok,n,mode):
    B,E,S=z.shape
    if not (z.dtype==np.float64 and ok.dtype==bool and z.shape==ok.shape and E%2==0 and
            1<=B<=4096 and S==n+E//2-1 and np.isfinite(z).all() and np.abs(z).max()<=24 and
            ok.any(axis=2).all() and not np.any(ok & (np.arange(S)>=n+np.arange(E)[:,None]//2))):
        raise ValueError('potentials or support')
    return destinations(n,E//2,mode)

def infer(z,ok,n,mode='connected'):
    dest,K=check(z,ok,n,mode)
    B,E,S=z.shape;D=dest.shape[-1]
    a=np.where(ok,z,-np.inf)
    shift=a.max(axis=-1,keepdims=True);w=np.exp(a-shift)
    f=[np.zeros((B,D))];f[0][:,0]=1
    for t in range(E):
        trans=(w[:,t]@K).reshape(B,D,D)
        f.append((f[-1][:,None,:]@trans)[:,0,:])
    norm=f[-1][:,-1]
    if not (norm>0).all():raise ValueError('no compatible graph')
    r=np.zeros((B,D));r[:,-1]=1
    mu=np.empty_like(z)
    for t in reversed(range(E)):
        nxt=r[:,dest]
        mu[:,t]=w[:,t]*(nxt@f[t][:,:,None])[:,:,0]/norm[:,None]
        r=(w[:,t,None,:]@nxt)[:,0,:]
    return np.log(norm)+shift[:,:,0].sum(axis=1),mu

def decode(z,ok,n,mode='connected'):
    # Highest total potential. First source index breaks exact ties at each suffix.
    dest,_=check(z,ok,n,mode)
    B,E,S=z.shape;D=dest.shape[-1]
    v=np.full((B,D),-np.inf);v[:,-1]=0
    choice=[]
    for t in reversed(range(E)):
        cand=v[:,dest]+np.where(ok[:,t,:,None],z[:,t,:,None],-np.inf)
        choice.append(cand.argmax(1))
        v=cand.max(1)
    if not np.isfinite(v[:,0]).all():raise ValueError('empty support')
    state=np.zeros(B,dtype=int);res=[]
    for take in reversed(choice):
        src=take[np.arange(B),state];res.append(src)
        state=dest[src,state]
    return v[:,0],np.stack(res,axis=1)

def check_small(path):
    source=path.read_bytes()
    assert hashlib.sha256(source).hexdigest()=='f3485d570f282f3d7afe0062ffc3d3a929ef38abd849ee3a3f91ef85f562fc57'
    counts=[]; maxerr=np.zeros(3); diff=0;grad=0
    for m in (2,3):
        E,S=2*m,m+2
        rows=[(x,s,g)for x,s,g,y in map(json.loads,source.splitlines()) if len(s)==m]
        ix=np.arange(E)
        for pos in range(0,len(rows),256):
            chunk=rows[pos:pos+256];B=len(chunk)
            z=(((np.arange(B)[:,None,None]+pos)*11+ix[None,:,None]*3+np.arange(S)[None,None,:]*5)%7-3).astype(float)
            ok=np.zeros_like(z,dtype=bool)
            for i,(x,s,g) in enumerate(chunk):
                vals=x+[row[-1] for row in s[:-1]]
                obs=[v for row in s for v in row[::2]]
                ok[i]=(np.array(obs)[:,None]==np.array(vals))&(np.arange(S)<3+ix[:,None]//2)
            logZ,mu=infer(z,ok,3)
            vmax,pred=decode(z,ok,3)
            for i,(_,_,g) in enumerate(chunk):
                allg=np.array(g)
                q=z[i,ix,allg].sum(axis=1)
                w=np.exp(q)
                ref=np.zeros_like(z[i])
                np.add.at(ref,(ix,allg),w[:,None]/w.sum())
                err=[abs(math.log(w.sum())-logZ[i]),np.abs(mu[i]-ref).max(),abs(vmax[i]-q.max())]
                maxerr=np.maximum(maxerr,err)
                assert np.array_equal(allg[q.argmax()],pred[i])
            if pos==0:
                for mode in ('connected','local','count'):
                    for j in range(3):
                        h=1e-5
                        v=np.sin(z*(j+1)+.35)
                        _,p=infer(z,ok,3,mode)
                        a=infer(z+h*v,ok,3,mode)[0];b=infer(z-h*v,ok,3,mode)[0]
                        diff=max(diff,np.abs((a-b)/(2*h)-(v*p).sum(axis=(1,2))).max())
                        grad+=B
        counts.append(len(rows))
    assert max(maxerr)<1e-12 and diff<1e-8
    return dict(rows=counts,maxerrs=maxerr.tolist(),directional_checks=grad,max_gradient_error=float(diff))

def wide():
    n=6;m=6;S=11;E=12
    ok=np.array([np.arange(S)<n+np.arange(E)[:,None]//2])
    z=np.zeros((1,E,S))
    total=0
    for forbidden in itertools.product((0,1),repeat=m-1):
        total+=(-1)**sum(forbidden)*math.prod((n+i-sum(forbidden[:i]))**2 for i in range(m))
    l,p=infer(z,ok,n);_,g=decode(z,ok,n)
    assert abs(float(l[0])-math.log(total))<1e-12 and np.allclose(p.sum(axis=2),1)
    assert set(range(6,11))<=set(g[0])
    bad=ok.copy();bad[:,:,10]=False
    for solver in (infer,decode):
        try:solver(z,bad,n)
        except ValueError:pass
        else:raise AssertionError('infeasible accepted')
    return dict(arity=n,steps=m,all_ones_multiply_count=total,states=32,first=g[0].tolist(),infeasible_refusals=2)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int);p.add_argument('--labeled',type=Path);a=p.parse_args()
    path=a.labeled or a.out.with_name('d12xa3-material.labeled.jsonl')
    d=dict(route='connected assignment partition marginals MAP and independent analytic oracle',source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),numpy=np.__version__,small=check_small(path),wide=wide())
    a.out.write_text(json.dumps(d,sort_keys=True,indent=1))

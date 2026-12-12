"""Factor connected-reuse partition by mandatory-source incidence components.
Trusted bounded CPU NumPy inputs only. Probabilities/logZ are numerically equivalent,
not byte-identical. No decoding replacement; use the original score decoder.
"""
from functools import lru_cache
import numpy as np

def shape(ok,n):
 if type(ok)is not np.ndarray or ok.dtype!=bool or ok.ndim!=3 or type(n)is not int:raise ValueError('typed support')
 B,E,S=ok.shape;m=E//2
 if not(3<=n<=6 and 1<=m<=6 and E==2*m and 1<=B<=4096 and S==n+m-1 and ok.any(2).all()):raise ValueError('bounded shape')
 if np.any(ok&(np.arange(S)>=n+np.arange(E)[:,None]//2)):raise ValueError('future source')
 return B,E,S

class Layout:
 def __init__(self,ok,n):
  B,E,S=shape(ok,n);self.ok=ok.copy();self.n=n;self.groups=[];buckets={}
  for b in range(B):buckets.setdefault(ok[b,:,n:].tobytes(),[]).append(b)
  for ids in buckets.values():
   row=ok[ids[0]];p=list(range(E));regs={}
   def root(a):
    while a!=p[a]:p[a]=p[p[a]];a=p[a]
    return a
   for j in range(n,S):
    sites=np.flatnonzero(row[:,j]).tolist()
    if not sites:raise ValueError('unreachable mandatory source')
    for t in sites[1:]:p[root(t)]=root(sites[0])
   coupled={};free=[]
   for t in range(E):
    if row[t,n:].any():coupled.setdefault(root(t),[]).append(t)
    else:free.append(t)
   for j in range(n,S):
    sites=np.flatnonzero(row[:,j]);regs.setdefault(root(int(sites[0])),[]).append(j)
   groups=[(tuple(pos),tuple(regs[r]))for r,pos in sorted(coupled.items(),key=lambda x:x[1][0])]
   self.groups.append((np.asarray(ids,dtype=int),tuple(free),tuple(groups)))

@lru_cache(None)
def kernel(S,regs):
 D=1<<len(regs);state=np.arange(D);bits={j:1<<i for i,j in enumerate(regs)};dest=np.stack([state|bits.get(j,0)for j in range(S)])
 return dest,np.eye(D)[dest].reshape(S,-1)

def sub(z,ok,regs):
 B,E,S=z.shape;dest,K=kernel(S,regs);D=dest.shape[-1];a=np.where(ok,z,-np.inf);shift=a.max(2,keepdims=True);w=np.exp(a-shift);f=[np.zeros((B,D))];f[0][:,0]=1.
 for t in range(E):
  trans=(w[:,t]@K).reshape(B,D,D);f.append((f[-1][:,None,:]@trans)[:,0,:])
 norm=f[-1][:,-1]
 if not(norm>0).all():raise ValueError('no compatible graph')
 r=np.zeros((B,D));r[:,-1]=1.;mu=np.empty_like(z)
 for t in reversed(range(E)):
  nxt=r[:,dest];mu[:,t]=w[:,t]*(nxt@f[t][:,:,None])[:,:,0]/norm[:,None];r=(w[:,t,None,:]@nxt)[:,0,:]
 return np.log(norm)+shift[:,:,0].sum(1),mu

def infer(z,ok,n,layout=None):
 B,E,S=shape(ok,n)
 if type(z)is not np.ndarray or z.dtype!=np.float64 or z.shape!=ok.shape or not np.isfinite(z).all()or np.abs(z).max()>24:raise ValueError('typed finite potentials')
 if layout is None:layout=Layout(ok,n)
 elif type(layout)is not Layout or layout.n!=n or not np.array_equal(layout.ok,ok):raise ValueError('layout scope mismatch')
 result=np.zeros(B);mu=np.zeros_like(z)
 for ids,free,groups in layout.groups:
  if free:
   ix=np.ix_(ids,np.asarray(free),np.arange(S));a=np.where(ok[ix],z[ix],-np.inf);shift=a.max(2,keepdims=True);w=np.exp(a-shift);norm=w.sum(2,keepdims=True);result[ids]+=(np.log(norm[:,:,0])+shift[:,:,0]).sum(1);mu[ix]=w/norm
  for sites,regs in groups:
   ix=np.ix_(ids,np.asarray(sites),np.arange(S));ln,p=sub(z[ix],ok[ix],regs);result[ids]+=ln;mu[ix]=p
 return result,mu

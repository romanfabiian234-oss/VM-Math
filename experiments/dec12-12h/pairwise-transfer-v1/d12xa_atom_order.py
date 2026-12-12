"""Optional constant-role specialist. Soft score for application order,
not a trusted parser. Requires the caller's existing exact class posterior.
All supplied words are masked; no answer, value or gold rule enters logits.
"""
import torch
import numpy as np
from functools import lru_cache
from collections import Counter
from d12xa_minimal_replay import decode
import d12xa_reference as R
S=R.S;B=S.B;V=S.V
ACTIONS=(
 ('hxy','x0*x1*2'),('xy/h','x0*x1/2'),('hx/y','x0*2/x1'),('x/h/y','x0/2/x1'),('x/y/h','x0/x1/2'),('h/x/y','2/x0/x1'),
 ('(x+y)h','(x0+x1)*2'),('(x-y)h','(x0-x1)*2'),('(x+y)/h','(x0+x1)/2'),('(x-y)/h','(x0-x1)/2'),
 ('xh+y','x0*2+x1'),('xh-y','x0*2-x1'),('y-xh','x1-x0*2'),
 ('x/h+y','x0/2+x1'),('x/h-y','x0/2-x1'),('y-x/h','x1-x0/2'),
 ('x+y+h','x0+x1+2'),('x+y-h','x0+x1-2'),('x-y+h','x0-x1+2'),('x-y-h','x0-x1-2'),
 ('(x+h)y','(x0+2)*x1'),('(x-h)y','(x0-2)*x1'),('x(y/h)','x0*(x1/2)'),('h(x/y)','2*(x0/x1)'))
def programs():
    names={}
    for n,(name,expr)in enumerate(ACTIONS):
        _,p,_=decode(expr)
        for b in (0,1):
            plan=tuple((1-i if b and i<2 else i)for i in p[:3])+p[3:]
            names.setdefault(B.ext.key(plan),(n,b,plan))
    return tuple(names.values())
TABLE=programs()
@lru_cache(maxsize=10)
def keys(h):
    z=tuple(V.key(h,p)for n,b,p in TABLE)
    if len(set(z))!=len(z):raise ArithmeticError('duplicate class mass')
    return z
ARMS=('flat','no_anchor','scramble','anchored')
ORDER=tuple(set(x.split())for x in (
    'more plus extra additional earns earned received added gets higher increased',
    'gave lost fewer less difference sold older before spends spent paid ate took removed donated left sent used remaining',
    'as than twice times triple thrice double',
    'half third quarter fourth',
    'each every per costs daily hourly weekly apiece',
    'split divided evenly equally shared',
    'total together sum combined overall altogether both all',
    'only left remaining now change need needs still',
    'then after before next finally first',
    'dollar dollars $ cost price paid earn spends',
    'hour hours minute minutes second seconds year years day days month months week weeks'))
def cues(words):
    s=set(words)
    return [float(bool(g&s))for g in ORDER]
def localslots(t,b,k):
    p=[i for i,w in enumerate(t)if w=='<n>'][b]
    left=max((i for i in range(p)if t[i]in R.PUNCT or t[i]=='<n>'),default=-1)
    right=next((i for i in range(p+1,len(t))if t[i]in R.PUNCT or t[i]=='<n>'),len(t))
    a=t[max(left+1,p-5):p]
    z=t[p+1:min(p+6,right)]
    relation=[]
    if k is not None:
        l,r=sorted((k,p));mid=t[l+1:r];separate=any(w in R.PUNCT for w in mid)
        own=R.terms(z);marked=R.terms(t[k+1:k+5])
        relation=[float(k>p),float(abs(k-p)<5),float(not separate),float(bool(own&marked)),float('<n>'in mid)]
    else:relation=[0.]*5
    return cues(a)+cues(z)+relation
@lru_cache(maxsize=3000)
def representation(t,mode):
    if mode not in ARMS:raise ValueError(mode)
    h,k,tag,_=S.F.propose(t);ix=[i for i,w in enumerate(t)if w=='<n>']
    if len(ix)!=2:raise ValueError('expected two visible slots')
    if mode=='no_anchor':k=None
    if mode=='scramble'and k is not None:k=(k+1+int(B.fingerprint(t),16)%(len(t)-1))%len(t)
    f=[1.]+[float(h==m)for m in B.ATOMS]+[float(tag==z)for z in ('calendar','container','multiple','fraction','word','uncued')]
    goal=max((i+1 for i,w in enumerate(t[:-1])if w in ('.','!','?')),default=0)
    f+=cues(t)+cues(t[goal:])
    if k is not None:f+=cues(t[max(0,k-5):k])+cues(t[k+1:k+6])
    else:f+=[0.]*22
    x=[localslots(t,b,k)for b in (0,1)]
    if mode=='flat':x=[[.5*(u+v)for u,v in zip(*x)]]*2
    return [f+x[b]+x[1-b]+[float(b)]for b in (0,1)]
def indicators():
    result=[]
    for n,(name,expr)in enumerate(ACTIONS):
        fac=[bool(k in name)for k in ('+','-','/','/h','hx','xh','(x','y/','h/','/y')]
        result.append([float(n==j)for j in range(len(ACTIONS))]+[float(x)*.5 for x in fac])
    return torch.tensor(result,dtype=torch.float64)
MASK=indicators()
ACTION,ORIENT=map(lambda x:torch.tensor(x,dtype=torch.long),zip(*[(n,b)for n,b,p in TABLE]))
def logits(w,x):
    z=x@(w@MASK.T)
    return torch.cat((z[:,ORIENT,ACTION],z.new_zeros(len(x),1)),1)
def label(r):
    h=B.lexical(r[0]);cid=V.key(r[4],r[1][0]);index=keys(h)
    return index.index(cid)if cid in index else len(index)
def fit(rows,mode):
    x=torch.tensor([representation(r[0],mode)for r in rows],dtype=torch.float64)
    y=torch.tensor([label(r)for r in rows])
    w=torch.zeros(x.shape[-1],MASK.shape[1],dtype=x.dtype,requires_grad=True)
    opt=torch.optim.Adam([w],lr=.06)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=144,eta_min=.001)
    history=[]
    for _ in range(144):
        opt.zero_grad(set_to_none=True)
        z=logits(w,x)
        loss=torch.nn.functional.cross_entropy(z,y,reduction='sum')+.7*w.square().sum()
        loss.backward();opt.step();scheduler.step();history.append(float(loss.detach()))
    return w.detach(),B.fingerprint(history)
def posterior(w,view,mode):
    x=torch.tensor([representation(t,mode)for t,ns in view],dtype=torch.float64)
    z=logits(w,x).numpy()
    for v,(t,ns)in zip(z,view,strict=True):
        h=B.lexical(t)
        v[:-1]=np.where([V.evaluate(h,p,*ns)is not None for n,b,p in TABLE],v[:-1],-np.inf)
    p=np.exp(z-z.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    return p
def combine(base,proposal,h):
    classes=keys(h)
    prior=np.bincount(S.LABELS,weights=base)
    joint=prior*(1+proposal[-1])
    joint[list(classes)]+=proposal[:-1]
    top=int(joint.argmax())
    if top in classes:
        p=TABLE[classes.index(top)][2]
        return top,h,p
    i=int(np.where(S.LABELS==top,base,-1).argmax())
    return top,*S.SPACE[i]

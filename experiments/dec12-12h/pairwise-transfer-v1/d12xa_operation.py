"""Operation-shape scorer over masked natural language only.
Joint first/root classes ignore subtraction and division root orientation; each
equivalent pair of operations counts once per training example. This is NOT an
oracle: the inferred distribution never sees the mathematical target.
"""
import numpy as np
import torch
from collections import Counter,defaultdict
from functools import lru_cache
import d12xa_semantic_public as S
B=S.B;V=S.V
GROUPS=tuple(frozenset(row.split()) for row in (
    'more extra increased added additional older longer larger farther greater above higher greater plus',
    'less fewer younger lower under smaller shorter difference minus below cheaper decreased',
    'times fold triple triples tripled threefold twice thrice doubled doubles double quadruple',
    'half halves quarter quarters fourth third thirds fourths',
    'time hour hours minutes minute seconds second',
    'week weeks daily day days every weekly',
    'monthly months year annually years yearly month',
    'dozen dozens pair pairs',
    'gave spent sold lost eaten used paid away took cost removed sent donated discarded broken broke',
    'gain gained earn earned found collected received bought saved arrived added got increased purchased',
    'left remaining need needs needed additional still remain change balance rest until',
    'total get sum all together both combined altogether overall across add joint',
    'each per every costs price rate apiece',
    'equal equally share shared divide split divided distributed groups parts evenly',
    'average mean',
    'two three four seven dozen twelve sixty',
    'before previously earlier first initially originally old started',
    'after then finally eventually now next later',
    'many much how what calculate find determine',
    'than as compared',
    'same again another also repeat repeated second identical',
    'if when suppose would could',
    'dollar dollars cents price cost paid earn spends $',
    'distance far speed miles kilometers traveled travel',
    'remaining period currently start begin end now',
    'keep keeps only retained',
    'but except because including also besides apart'))
def shape(p):
    return 4*p[3]+(p[4]if p[4]<4 else 1 if p[4]==4 else 3)
@lru_cache(maxsize=1)
def masks():
    accepted=defaultdict(set)
    for (h,p),cid in zip(S.SPACE,S.LABELS):accepted[h,int(cid)].add(shape(p))
    out=np.zeros((len(S.SPACE),16))
    for i,((h,_),cid)in enumerate(zip(S.SPACE,S.LABELS)):
        k=sorted(accepted[h,int(cid)])
        out[i,k]=1/len(k)
    return accepted,out
def labels(row):
    t,p,ns,y,h=row
    if h is None:
        n=len(ns);indices=B.eqs(n)[B.ext.key(p)]
        return {shape(B.lattice(n)[i])for i in indices}
    return masks()[0][h,V.key(h,p[0])]
def decorate(t):
    boundary=max((i for i,w in enumerate(t[:-1])if w in ('.','?','!')),default=-1)
    tags=[];n=0;token=set()
    for j,w in enumerate(t):
        token.add(('word',S.U.canon(w)))
        if w=='<n>':n+=1
        for k,g in enumerate(GROUPS):
            if w in g:
                tags.append((k,j,n,j>boundary))
    order=set();bag={('tag',k)for k,j,n,q in tags}
    for i,(k,j,n,q)in enumerate(tags):
        order.add(('stage',k,min(n,2)))
        if q:order.add(('goal',k))
        if j>0 and t[j-1]=='<n>':order.add(('post',k))
        if j+1<len(t)and t[j+1]=='<n>':order.add(('pre',k))
        for l,w,_,_ in tags[i+1:]:
            if j==w:continue
            order.add(('order',k,l))
            if w-j<=4:order.add(('local',k,l))
            if q:break
    return token,bag,order
def matrix(rows,held,mode):
    features=[decorate(t)for t in rows+held]
    blocks=[np.ones((len(features),1))]
    for q in range(3):
        active=[r[q]for r in features]
        df=Counter(k for v in active[:len(rows)]for k in v)
        vocab={k:i for i,k in enumerate(sorted(k for k,v in df.items()if v>=3))}
        x=np.zeros((len(features),len(vocab)))
        for i,s in enumerate(active):
            x[i,[vocab[k]for k in s if k in vocab]]=1.
        x=x/np.maximum(1,np.linalg.norm(x,axis=1,keepdims=True))
        if mode=='prior'or mode=='words'and q or mode=='bag'and q==2:x[:]=0
        blocks.append(x)
    if mode not in ('prior','words','bag','ordered'):raise ValueError('mode')
    return torch.as_tensor(np.concatenate(blocks,1))
def learn(rows,held,mode):
    n=len(rows);x=matrix([r[0]for r in rows],held,mode)
    y=torch.zeros((n,16),dtype=torch.bool)
    for i,r in enumerate(rows):y[i,sorted(labels(r))]=True
    if not y.any(1).all():raise ValueError('unlabeled operation')
    w=torch.zeros(x.shape[-1],16,dtype=x.dtype,requires_grad=True)
    opt=torch.optim.Adam([w],lr=.08)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=144,eta_min=.002)
    losses=[]
    for step in range(144):
        opt.zero_grad(set_to_none=True)
        z=x[:n]@w
        loss=(z.logsumexp(1)-z.masked_fill(~y,-torch.inf).logsumexp(1)).sum()+.25*w[1:].square().sum()+.05*w[0].square().sum()
        loss.backward()
        opt.step();sched.step();losses.append(float(loss.detach()))
    with torch.no_grad():
        p=(x[n:]@w).softmax(1).numpy()
    return p,dict(digest=B.fingerprint(losses),n_train=n,shape=count(y))
def count(y):return tuple(int(x)for x in y.sum(0))
def decode(mass,op):
    z=mass*(op @ masks()[1].T)
    out=[]
    for vec in z:
        joint=np.bincount(S.LABELS,weights=vec)
        label=int(joint.argmax());ix=int(np.where(S.LABELS==label,vec,-1).argmax())
        out.append((label,*S.SPACE[ix]))
    return out

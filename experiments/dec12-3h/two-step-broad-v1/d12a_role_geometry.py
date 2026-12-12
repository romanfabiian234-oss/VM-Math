"""A tiny number-blind compositional scorer over relation-local evidence.
It deliberately receives only the masked string, not numeric values, final
answer, raw source fields, or canonical target order. Meanings of manually
grouped lexical cues are features, never hard rules about which answer to emit.
"""
from functools import lru_cache
from collections import defaultdict
from itertools import permutations
import hashlib,random
import torch
import numpy as np
import d12a_broad_package as core

CUES=tuple(set(g.split()) for g in (
    'per each every apiece daily hourly weekly',
    'fewer less difference than compared',
    'more extra another additional greater larger',
    'total sum combined together altogether overall all',
    'remaining left rest still remain needed need',
    'lost gave spent sold removed away ate broken',
    'received got added earned more gained purchased',
    'divided evenly equally split shared groups',
    'times double triple twice half third quarter dozen',
    'day week month year minute second hour',
    '$ money cost costs price dollars cents paid pay',
    'before originally initial started first last',
    'after then now eventually final finally',
    'if when suppose until',
))
IGNORE=set('the a an this these that those their his her its from of for as to at from how much many had have has was were is are did could would should can it he she they in on which what and who'.split())
def lemma(s):
    if len(s)>4 and s.endswith('ies'):return s[:-3]+'y'
    if len(s)>3 and s.endswith('s') and not s.endswith('ss'):return s[:-1]
    return s
def terms(s):
    return set(lemma(w) for w in s if w not in IGNORE and (w.isalpha() or w=='$'))
def marks(s):
    ss=terms(s)
    return [bool(ss & g) for g in CUES]
def lexical(t,kind):
    visible=tuple(i for i,w in enumerate(t) if w=='<n>')
    boundary=[i for i,w in enumerate(t[:-1]) if w in ('.','!','?')]
    n=max(3,len(visible));q=boundary[-1]+1 if boundary else 0
    goal=t[q:];ask=terms(goal)
    doc=[1,len(visible)==2,n>3,len(boundary)>=2,any(w=='<n>' for w in goal)]+marks(t)+marks(goal)
    props=[];pos=[];spans=[];unit=[];slots=[]
    for j in range(n):
        present=j<len(visible)
        i=visible[j] if present else -1
        L=max([v for v in boundary+list(visible) if v<i],default=-1)+1
        R=min([v for v in boundary+list(visible) if v>i],default=len(t))
        left=t[max(L,i-5):i] if present else ()
        right=t[i+1:min(R,i+6)] if present else ()
        local=terms(left+right)
        first=next((lemma(w) for w in right if w.isalpha() and w not in IGNORE),None)
        slots.append(i);spans.append(local);unit.append(first)
        props.append([present and i>=q,first in ask,bool(terms(left)&ask),bool(terms(right)&ask),
                      min(3,len(local&ask))/3,'$' in left[-1:],i==L,i+1==R,len(right)<2]+marks(left)+marks(right))
        pos.append([1,not present,j==0,j==n-1,j/(n-1),i/max(1,len(t)),len(visible)==2])
    pair=[];orient=[]
    for i,ii in enumerate(slots):
        for j,jj in enumerate(slots):
            a,b=sorted((ii,jj));both=a>=0 and b>a
            common=spans[i]&spans[j];between=t[a+1:b] if both else ()
            pair.append([both and not any(x in ('.','!','?') for x in between),
                both and (unit[i]==unit[j] and unit[i] is not None),
                bool(common),bool(common&ask),unit[i] in spans[j],unit[j] in spans[i],
                min(3,len(common))/3.0,any(w==',' for w in between)]+marks(between))
            orient.append([i<j,abs(i-j)==1,both and abs(ii-jj)<=5])
    # Matched wrong-binding control keeps masks, count, positions and global words.
    perm=list(range(n))
    if kind=='shuffle':
        rng=random.Random(int(core.fingerprint(t),16))
        while any(i==p for i,p in enumerate(perm)):rng.shuffle(perm)
    elif kind!='bound':raise ValueError('unknown relation mode')
    realigned=[a+props[perm[i]] for i,a in enumerate(pos)]
    paired=[orient[i*n+j]+pair[perm[i]*n+perm[j]] for i in range(n) for j in range(n)]
    return doc,realigned,paired

@lru_cache(maxsize=4)
def maps(n):
    i,j,k,u,v=torch.tensor(core.lattice(n)).T
    return u*6+v,i*14+u,j*14+4+u,k*14+8+v,(i*n+j)*10+u,(i*n+k)*10+4+v,(j*n+k)*10+4+v
def inputs(rows,mode,fit):
    groups=defaultdict(list)
    for j,r in enumerate(rows):groups[max(3,len(r[1]))].append(j)
    packs=[]
    for n,idx in groups.items():
        doc,slots,pairs=zip(*(lexical(rows[j][0],mode) for j in idx))
        data=tuple(torch.tensor(x,dtype=torch.float64) for x in (doc,slots,pairs))
        y=None
        if fit:
            y=torch.zeros((len(idx),len(core.lattice(n))),dtype=torch.bool)
            for j,i in enumerate(idx):
                ids=core.eqs(n)[core.ext.key(rows[i][2])];y[j,ids]=True
            if not y.any(1).all():raise ArithmeticError('label absent')
        packs.append((n,idx,data,y))
    return packs
def forward(data,w,n):
    doc,x,r=data
    a,b,c,d,e,f,g=maps(n)
    base=doc@w[0];slot=(x@w[1]).flatten(1);edge=(r@w[2]).flatten(1)
    return base[:,a]+slot[:,b]+slot[:,c]+slot[:,d]+edge[:,e]+edge[:,f]+edge[:,g]
def fit(T,mode):
    pack=inputs([(t,ns,p)for t,p,ns,y,h in T],mode,True)
    data=pack[0][2]
    w=[torch.zeros(x.shape[-1],k,dtype=torch.float64,requires_grad=True) for x,k in zip(data,(24,14,10))]
    opt=torch.optim.LBFGS(w,max_iter=65,line_search_fn='strong_wolfe')
    def close():
        opt.zero_grad(set_to_none=True);loss=2*sum(x.square().sum() for x in w)
        for n,ids,d,y in pack:
            z=forward(d,w,n)
            loss=loss+(z.logsumexp(-1)-z.masked_fill(~y,-torch.inf).logsumexp(-1)).sum()
        loss.backward();return loss
    opt.step(close)
    if not all(torch.isfinite(x).all() for x in w):raise ArithmeticError('nonfinite fit')
    return tuple(x.detach() for x in w)
def predict(w,view,mode):
    out=[None]*len(view)
    for n,idx,data,_ in inputs(view,mode,False):
        logits=forward(data,w,n).numpy()
        for j,i in enumerate(idx):out[i]=logits[j]
    return out

"""Raw masked references, exploratory soft features.
Local repeated words and pronouns can suggest attachment and comparison
orientation. This is NOT a coreference proof. Avoids hard masking, author data,
single-story rules, name vocabulary and values. For two-visible inputs only.
"""
from functools import lru_cache
import d12xa_semantic_public as S
from d12xa_effects import lookup
import torch
import numpy as np
B=S.B;V=S.V
PUNCT=set('. , ; ! ? :'.split())
REL=set('than as compared relative versus vs'.split())
EXCESS=set('more extra greater farther further higher most additional older longer larger above over'.split())
DEFICIT=set('less fewer shorter younger under smaller lower below behind'.split())
SCALAR=set('times fold double doubles twice thrice triple triples quadruple'.split())
KIND=(EXCESS,DEFICIT,SCALAR)
FRACTION=set('half halves third thirds quarter quarters fourth fourths'.split())
ACTIONS=(set('again repeated repeats repeat same another second both identical matching extra additional'.split()),
         set('twice double doubled doubles doubling thrice triple tripled triples three four quadruple quadrupled'.split()),
         FRACTION,set('bought sold lost kept gave spent earned received missed broke used removed'.split()))
PRONOUN={'i':'speaker','mine':'speaker','my':'speaker','me':'speaker','your':'listener','you':'listener','yours':'listener',
         'he':'male','him':'male','his':'male','she':'female','her':'female','hers':'female',
         'they':'group','them':'group','their':'group','we':'group','us':'group','our':'group'}
SKIP=set("""a about above according across after all altogether among an and are at be been before both by can could did do does each either end equal enough even every except extra
for from get gets got had has have held here hold holds how if in into is it its just last left like many may might much no now of off on once one only or other out over per put
remain remaining rest since so some still such than that the then there these this those through to together too total up was were what when where which while who whom will with would
number amount count total combined sum both originally there more fewer as same much first second different every all during exactly altogether entire from another a s""".split())
SKIP |= REL|EXCESS|DEFICIT|SCALAR|set.union(*ACTIONS)
def terms(seq):
    return frozenset(PRONOUN.get(w,S.U.canon(w))for w in seq if w.isalpha()and w not in SKIP)
def windows(t):
    pos=[i for i,w in enumerate(t)if w=='<n>']
    if len(pos)!=2:raise ValueError('two slots required')
    out=[]
    for i in pos:
        l=max((k for k in range(i)if t[k]in PUNCT or t[k]in ('<n>','and','but')),default=-1)
        r=next((k for k in range(i+1,len(t))if t[k]in PUNCT or t[k]in ('<n>','and','but')),len(t))
        left=t[max(l+1,i-10):i];right=t[i+1:min(i+14,r)]
        anchors=[k for k,w in enumerate(right)if w in REL]
        at=anchors[-1] if anchors else len(right)
        after=right[at+1:]
        out.append((i,left,right[:at],after,terms(left),terms(right[:at]),terms(after)))
    return out
def link(a,b):
    common=len(a&b)
    return [float(common>0),min(common,3)/3,common/(max(1,len(a)*len(b))**.5)]
@lru_cache(maxsize=2048)
def features(t):
    a=windows(t);result=[]
    for j,(pos,l,r,tail,owner,item,obj)in enumerate(a):
        _,_,_,_,base,other,_=a[1-j]
        ref=base|other
        relref=any(w in l for w in ('which','who','that'))
        # Relative clause subject evidence vs comparison-object evidence.
        raw=link(owner,base)+link(owner,other)+link(obj,base)+link(obj,other)+link(item,other)
        raw+=[float(relref),float(bool(tail)),float(bool(owner)),float(bool(obj))]
        subj=link(owner,ref)[2];target=link(obj,ref)[2]
        signal=[subj,target,subj-target,float(relref),float(bool(ref&(obj-owner))),float(bool(ref&(owner-obj)))]
        features_j=[]
        for markers in KIND:
            seen=bool(set(r[:5])&markers)
            features_j.extend([float(seen),*(v if seen else 0. for v in signal)])
        # A later action/repeat can refer to an earlier noun phrase. Exclude
        # words inside the slot's own immediate phrase from local anchors.
        own=(owner|item)-ref
        touched=[[0.]*4 for _ in ACTIONS]
        for k,w in enumerate(t):
            if not any(w in v for v in ACTIONS):continue
            start=max((i for i in range(k)if t[i]in PUNCT or t[i]=='<n>'),default=-1)
            end=next((i for i in range(k+1,len(t))if t[i]in PUNCT or t[i]=='<n>'),len(t))
            words=terms(t[k+1:min(k+8,end)]);before=terms(t[max(start+1,k-5):k])
            marks=[float(bool(own&words)),float(bool(own&before)),link(item,words)[2],link(owner,words)[2]]
            for u,group in enumerate(ACTIONS):
                if w in group:touched[u]=[max(a,b)for a,b in zip(touched[u],marks)]
        features_j.extend(v for row in touched for v in row)
        features_j.extend(raw)
        result.append(tuple(features_j))
    return tuple(result)

@lru_cache(maxsize=1)
def contrasts():
    table=lookup(2)
    z=torch.tensor([table[k][0]for k in S.SPACE],dtype=torch.float64)
    return z.flatten(1).T.contiguous()
def pack(rows,mode):
    rows=list(rows)
    x=torch.tensor([features(r[0])for r in rows],dtype=torch.float64)
    if mode=='average':x=x.mean(1,keepdim=True).expand_as(x)
    elif mode=='scramble':
        swap=torch.tensor([int(B.fingerprint(r[0]),16)%2 for r in rows],dtype=torch.bool)
        x[swap]=x[swap].flip(1)
    elif mode!='aligned':raise ValueError('arm')
    return x
def residual(w,x):
    # The aggregate control retains the slot average but no directional contrast.
    return .45*((x@w).flatten(1)@contrasts())
def fit(rows,aux,mode):
    data=S.tensor(rows);x=pack(rows,mode);w=S.initialize(data)
    w.append(torch.zeros(x.shape[-1],17,dtype=torch.float64,requires_grad=True))
    opt=torch.optim.Adam(w,lr=.04)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=S.STEPS,eta_min=.0005)
    history=[]
    for _ in range(S.STEPS):
        opt.zero_grad(set_to_none=True)
        z,r=S.forward(w,data);z=z+residual(w[-1],x);target=data[-1]
        value=(z.logsumexp(1)-z.masked_fill(~target,-torch.inf).logsumexp(1)).sum()
        value=value+.35*torch.nn.functional.cross_entropy(r,data[-2],reduction='sum')
        for n,u,q,y in aux:
            p=S.U.G.forward(u,w,n)+q@w[3]
            value=value+(p.logsumexp(1)-p.masked_fill(~y,-torch.inf).logsumexp(1)).sum()
        value=value+2*sum(v.square().sum()for v in w)
        value.backward()
        if not torch.isfinite(value):raise ArithmeticError('nonfinite')
        opt.step();sched.step();history.append(float(value.detach()))
    return [v.detach()for v in w],B.fingerprint(history)
def predict(w,view,mode):
    data=S.tensor([(t,)for t,ns in view],False)
    z,r=S.forward(w,data);z=z+residual(w[-1],pack(view,mode))
    result=[]
    for raw,head,(t,ns)in zip(z.numpy(),r.numpy(),view,strict=True):
        good=np.concatenate([S.execute_all(ns+(ns[h]if h<2 else h,))[1]for h in V.FAMILIES])
        logits=np.where(good,raw,-np.inf);prob=np.exp(logits-logits.max());prob/=prob.sum()
        mass=np.bincount(S.LABELS,weights=prob)
        cid=int(mass.argmax())
        h,p=S.SPACE[int(np.argmax(np.where(S.LABELS==cid,prob,-1)))]
        y=V.evaluate(h,p,*ns)
        if y is None or cid!=V.key(h,p):raise ArithmeticError('illegal forecast')
        result.append((cid,h,y,V.FAMILIES[int(head.argmax())],p))
    return result

"""Learned two-argument comparison frame, not a complete solver.
Each of 12 latent propositions competes against an explicit OTHER option.
Input is masked text only. The model may learn to ignore every cue. Exact
partial-integer class identity (not tree spelling) determines supervision.
"""
from collections import Counter
from functools import lru_cache
from itertools import product
import numpy as np
import torch
import d12xa_reference as R
S=R.S;V=S.V;B=S.B
def candidates():
    choices=[]
    for b in (0,1):
        d=1-b
        for u,v in ((0,0),(1,0),(2,0),(3,0),(2,1),(3,4)):
            p=b,d,2,u,v
            choices.append((b,d,u,v,p,V.key(b,p)))
    if len({r[-1]for r in choices})!=12:raise ArithmeticError('expected 12 comparison frames')
    return tuple(choices)
FRAMES=candidates()
CLASSES=tuple(f[-1]for f in FRAMES)
def label(row):
    cid=V.key(row[4],row[1][0])
    return CLASSES.index(cid)if cid in CLASSES else 12
def flags(t):
    asks=[j for j,w in enumerate(t)if w in ('how','what','calculate','find','determine')]
    start=asks[-1]if asks else max([0]+[j+1 for j,w in enumerate(t[:-1])if w in ('?','.','!')])
    question=t[start:]
    total=bool(set(t)&set('sum together combined joint altogether both total all across add'.split()))
    diff=bool(set(question)&(R.EXCESS|R.DEFICIT|{'difference','gap'}))
    hidden=bool(set(t)&(R.FRACTION|R.SCALAR-{'times','fold'}|set('two three four dozen seven six pair pairs weekly'.split())))
    rate=bool(set(t)&set('each every per daily day month year minute hour seconds week'.split()))
    return total,diff,hidden,rate
def mention(t,pos):
    right=[]
    for w in t[pos+1:pos+10]:
        if w in R.PUNCT or w=='<n>':break
        right.append(w)
    group=(R.EXCESS,R.DEFICIT,{'times','fold','for'})
    states=[]
    for words in group:
        states.append(next((1 if j==0 else .75 if j<=2 else .33 for j,w in enumerate(right)if w in words),0))
    return states,('than'in right or 'as'in right or 'compared'in right)
def inputs(t,mode):
    if mode not in ('aligned','no_owner','misbound','bag'):raise ValueError(mode)
    windows=R.windows(t);total,diff,hidden,rate=flags(t)
    fs=[]
    for b,d,u,v,p,cid in FRAMES:
        j,l,r,obj,subject,unit,relative=windows[d]
        _,_,_,_,name,item,_=windows[b]
        ref=name|item
        magnitude,comp=mention(t,j)
        if mode=='bag':
            alt,second=mention(t,windows[b][0])
            magnitude=[max(x,y)for x,y in zip(magnitude,alt)];comp|=second
        high,low,mult=magnitude
        known=R.link(subject,ref)[2];unknown=R.link(relative,ref)[2]
        inherited=bool(set(l)&{'which','who','that'})and j>windows[b][0]
        if mode in ('no_owner','bag'):known=unknown=inherited=0
        if mode=='misbound'and int(B.fingerprint(t),16)%2:known,unknown=unknown,known
        # These are soft linguistic hypotheses, never hard masks.
        summed=v==0
        additive=u<2;forward=u in(0,2)
        strength=high+low if additive else mult
        polarity=(high-low if additive else mult)*(1 if forward else -1)
        shape=1 if summed else -1
        cue=(total and summed)or(diff and not summed)
        features=[1,total,diff,hidden,rate,comp,high,low,mult,hidden and total,rate and total,d==0,
                  total*shape,diff*shape,cue,summed,additive,forward,
                  strength,strength*total,strength*comp,strength*hidden,polarity,
                  polarity*known,polarity*unknown,polarity*inherited,polarity*comp,
                  polarity*total,polarity*(unknown-known),polarity*(unknown-known)*comp,
                  float(bool(unit&item)),float(bool(ref&relative)),float(bool(ref&subject))]
        if mode in ('no_owner','bag'):features[-2:]=[0,0]
        if mode=='bag':features[-3]=0
        if mode=='misbound'and int(B.fingerprint(t),16)%2:features[-2:]=features[-2:][::-1]
        raw=[1,total,diff,hidden,rate,comp,high,low,mult,known,unknown,float(inherited)]
        features+=[int(u==k)*x for k in range(4)for x in raw]
        fs.append(features)
    return fs
def collect(view,mode):
    return torch.tensor([inputs(t,mode)for t in view],dtype=torch.float64)
def fit(rows,mode):
    x=collect([r[0]for r in rows],mode)
    y=torch.tensor([label(r)for r in rows])
    w=torch.zeros(x.shape[-1],dtype=torch.float64,requires_grad=True)
    opt=torch.optim.Adam([w],lr=.08)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=144,eta_min=.0005)
    history=[]
    for _ in range(144):
        opt.zero_grad(set_to_none=True)
        z=x@w
        z=torch.cat((z,z.new_zeros(len(z),1)),1)
        v=torch.nn.functional.cross_entropy(z,y,reduction='sum')+.5*w.square().sum()
        v.backward();opt.step();scheduler.step();history.append(float(v.detach()))
    return w.detach(),B.fingerprint(history)
def route(w,view,mode):
    scores=(collect([t for t,ns in view],mode)@w).numpy()
    output=[]
    for z,(t,ns)in zip(scores,view,strict=True):
        legal=[V.evaluate(b,p,*ns)is not None for b,d,u,v,p,c in FRAMES]
        vals=np.where(legal,z,-np.inf)
        i=int(vals.argmax())
        if vals[i]<=0:output.append(None);continue
        b,d,u,v,p,c=FRAMES[i]
        output.append((c,b,p,V.evaluate(b,p,*ns)))
    return output

"""Research-only nonnegative-final critic. It improved one reused source but
failed open-domain transfer. Never silently use this profile on signed answers.

This file and its imports from the packaged VM-Math release support completely
local reproduction. No raw questions, weights or service credentials included.
"""
import argparse,math,json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
from d12a_broad_package import lattice,runplan,eqs,ext,apply,fingerprint,prepare,design_extended,Virtual,parse_extended,final
from d12a_projection_runtime import logits,execute_all,_index

VARIANTS=('mass','magnitude','full')
def classes(n):return _index(n)[1]
def measures(ns):return [runplan(ns,p) for p in lattice(len(ns))],None
def groups(T,A):
    panels=T+A
    freq=Counter(w for r in T for w in set(r[0]))
    def grams(t):
        x=['?' if freq[w]<9 else w for w in t]
        return set(zip(x,x[1:],x[2:],x[3:]))
    vec=[grams(r[0]) for r in panels]
    roots=list(range(len(panels)))
    def root(i):
        while roots[i]!=i:
            roots[i]=roots[roots[i]];i=roots[i]
        return i
    probes=0
    for i in range(len(T)):
        for j in range(i+1,len(panels)):
            if min(len(vec[i]),len(vec[j]))<.68*max(len(vec[i]),len(vec[j])):continue
            n=len(vec[i]&vec[j])
            if n >= .68*(len(vec[i])+len(vec[j])-n):
                roots[root(j)]=root(i);probes+=1
    ids=[root(i) for i in range(len(panels))]
    fold=[int(fingerprint(panels[i][0]),16)%3 for i in ids]
    return fold[:len(T)],fold[len(T):],dict(edges=probes,components=len(set(ids[:len(T)])),max_group=max(Counter(ids).values()))

def candidates(ns,z):
    labels=classes(len(ns));values,_=measures(ns)
    legal=np.array([x is not None for x in values])
    logits=np.where(legal,z,-np.inf)
    prob=np.exp(logits-logits.max());prob/=prob.sum()
    totals=np.bincount(labels,weights=prob)
    by=np.full(len(totals),-1,dtype=np.int64)
    for i in np.argsort(-prob,kind='stable'):
        if not legal[i]:break
        if by[labels[i]]<0:by[labels[i]]=i
    return [(lattice(len(ns))[by[c]],float(totals[c]),values[by[c]]) for c in np.argsort(-totals,kind='stable') if by[c]>=0]

def shortlist(sample):
    # Same profile as nonnegative legal marginal: renormalization is constant
    # for one model across all permitted classes of a single prompt.
    return [i for i,r in enumerate(sample[3]) if r[2]>=0][:8]
def features(t,ns,h,p,q,y):
    i,j,k,u,v=p
    mid=apply(ns[i],u,ns[j]);lo=min(ns);hi=max(ns)
    count=len(ns);s=set(t)
    # Fixed dimensionless coarse statistics. Do not expose exact answer identities.
    ratio=math.log1p(abs(y))-math.log1p(hi)
    numeric=[mid<0,y==0,y==1,y in ns,y<lo,y>hi,abs(ratio)>2,abs(ratio)>4,
             max(-3,min(3,ratio)),min(3,abs(ratio)),min(3,abs(math.log1p(abs(mid))-math.log1p(hi))),
             min(3,abs(math.log1p(abs(mid))-math.log1p(y))),abs(mid) in ns,ns[i]==ns[j],
             ns[k]>abs(mid),min(ns[i],ns[j])==1]
    # A deliberately compact relation-feature critic. The lexical flags
    # condition preferences among existing hypotheses, never create labels.
    root=v if v<4 else (1 if v==4 else 3)
    op=[u==r for r in range(4)]+[root==r for r in range(4)]
    marks=[bool(s&set(g.split())) for g in (
       'each per every hourly daily apiece costs rate',
       'left remaining remain rest still after spent lost more fewer',
       'total together all altogether combined sum overall')]
    terms=[y*x for x in marks for y in op]
    ordinary=[math.log(max(1e-50,q)),math.log(len(eqs(count)[ext.key(p)]))]
    return ordinary+numeric+op+terms
def vector(sample,design):
    r,h,ns,rank,pos=sample;b=shortlist(sample)
    x=[features(r[0],ns,h,*rank[j]) for j in b]
    w={'mass':2,'magnitude':18,'full':50}[design]
    assert all(len(q)==50 for q in x)
    return [q[:w] for q in x],b,b.index(pos) if pos in b else None
def learn(items,design):
    pack=[vector(s,design) for s in items]
    rows=[(x,t) for x,b,t in pack if t is not None and len(x)>1]
    dim=len(rows[0][0][0]);X=torch.zeros(len(rows),8,dim,dtype=torch.double)
    mask=torch.zeros(len(rows),8,dtype=torch.bool);y=torch.tensor([t for _,t in rows])
    for i,(x,t) in enumerate(rows):
        a=torch.tensor(x,dtype=torch.double);X[i,:len(x)]=a-a.mean(0);mask[i,:len(x)]=True
    w=torch.zeros(dim,dtype=torch.double,requires_grad=True)
    loss_fn=torch.optim.LBFGS([w],lr=1.,max_iter=60,line_search_fn='strong_wolfe')
    def step():
        loss_fn.zero_grad()
        z=(X@w).masked_fill(~mask,-torch.inf)
        # weak ridge prior; log-probability coefficient constrained positive
        # by an explicit penalty on negative values.
        loss=F.cross_entropy(z,y,reduction='sum')+2*w.square().sum()+50*torch.relu(-w[0]).square()
        loss.backward();return loss
    loss_fn.step(step)
    assert torch.isfinite(w).all()
    return w.detach().numpy(),len(rows)

def predict_all(t,h,values,z,critics):
    labels=classes(len(values));plans=lattice(len(values));y,ok=execute_all(values)
    mask=ok&(y>=0)
    score=np.where(mask[None,:],z,-np.inf)
    w=np.exp(score-score.max(1,keepdims=True));prob=w/w.sum(1,keepdims=True)
    outputs=[]
    for a in np.concatenate((prob,prob.mean(0,keepdims=True)),0):
        totals=np.bincount(labels,a)
        ids=np.argsort(-totals,kind='stable')[:8]
        picks=[]
        for i in ids:
            if totals[i]<=0:break
            p=int(np.where(labels==i,a,-1).argmax())
            assert ok[p] and y[p]>=0
            picks.append((plans[p],totals[i],int(y[p])))
        x=np.array([features(t,values,h,*q) for q in picks])
        assert len(x)>0 and x.shape[1]==50 and np.isfinite(x).all()
        result={'base':(h,picks[0][0],None)}
        for name,coef in critics.items():
            u=int((x[:,:len(coef)]@coef).argmax())
            result[name]=(h,picks[u][0],None)
        outputs.append(result)
    return outputs


def build(train):
    previous=torch.get_num_threads()
    try:return _rebuild(train)
    finally:torch.set_num_threads(previous)

def _rebuild(train):
    T,A=prepare(train);f,g,_=groups(T,A);items=[]
    for j,seed in enumerate((37,83,109)):
        torch.set_num_threads(2)  # Reference training thread count.
        primary=[r for r,i in zip(T,f) if i!=j]
        auxiliary=[r for r,i in zip(A,g) if i!=j]
        held=[r for r,i in zip(T,f) if i==j]
        v,models,_,_,step=design_extended(primary,auxiliary,seed,('mean_trace',))
        for _ in range(360):step()
        torch.set_num_threads(1)  # Frozen OOF projection and critic fit.
        for start in range(0,len(held),32):
            rows=held[start:start+32]
            predictions=logits(models,[(r[0],r[2]) for r in rows])
            for r,(h,ns,z) in zip(rows,predictions,strict=True):
                ranked=candidates(ns,z[0].astype(float))
                target=next((i for i,(p,m,y) in enumerate(ranked) if ext.key(p)==ext.key(r[1]) and h==r[4]),None)
                if target is not None and ranked[target][2]!=r[3]:
                    raise ArithmeticError('gold alignment failed')
                items.append((r,h,ns,ranked,target))
    if len(items)!=597:raise ValueError('wrong sample size')
    payload={}
    for name in VARIANTS:
        coef,n=learn(items,name)
        payload[name]=dict(coefficients=coef.tolist(),n=n)
    return dict(forecasts=fingerprint(items),models=payload)

def unpack(doc):
    out={}
    for key,d in zip(VARIANTS,(2,18,50)):
        a=np.asarray(doc['models'][key]['coefficients'],dtype=float)
        if a.shape!=(d,) or not np.isfinite(a).all():raise ValueError('invalid critic')
        out[key]=a
    return out

def evaluate(models,test,doc):
    buf=test.read_bytes()
    if hashlib.sha256(buf).hexdigest()!='3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14':raise ValueError('test pin mismatch')
    weights=unpack(doc);lines=buf.splitlines();answers=[]
    rows=[];indices=[]
    for j,line in enumerate(lines):
        try:item=parse_extended(json.loads(line)['question'])
        except ValueError:continue
        rows.append(item);indices.append(j)
    for i in range(0,len(rows),32):
        batch=rows[i:i+32]
        for (t,ns),(atom,val,z) in zip(batch,logits(models,batch),strict=True):
            choices=predict_all(t,atom,val,z.astype(float),weights)
            answers.append([{name:runplan(val,r[1]) for name,r in x.items()} for x in choices])
    # No examination of reference answers until all forecasts have closed.
    y=[final(json.loads(lines[j])['answer']) for j in indices]
    results={name:[sum(x[i][name]==z for x,z in zip(answers,y,strict=True)) for i in range(len(models)+1)] for name in ('base',*VARIANTS)}
    return dict(total=len(lines),answered=len(answers),negative_targets_in_scope=sum(x<0 for x in y),
       numeric_correct=results,domain='nonnegative_final',
       warning='Bench diagnostic only. Per supplied model in order, then ensemble. Numeric agreement does not certify language understanding; general transfer gate failed.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train',type=Path);p.add_argument('--test',type=Path)
    p.add_argument('--critic',type=Path,required=True)
    p.add_argument('--model',nargs=2,action='append',metavar=('ARCHIVE','SHA256'))
    a=p.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    if a.train and not a.test and not a.model:
        payload=build(a.train)
        with a.critic.open('x') as f:json.dump(payload,f,allow_nan=False,sort_keys=True)
        print(json.dumps(payload))
    elif a.model and a.test and not a.train:
        models=[Virtual.from_archive(Path(f).read_bytes(),sig) for f,sig in a.model]
        print(json.dumps(evaluate(models,a.test,json.loads(a.critic.read_bytes()))))
    else:p.error('choose --train or --test with --model')

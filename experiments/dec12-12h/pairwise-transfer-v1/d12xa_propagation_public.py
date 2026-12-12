"""Research-only typed evidence added to VM-Math quantity-frame scores.

Run with --train path/to/GSM8K-train.jsonl and optionally --test path/to/GSM8K-test.jsonl.
Requires d12xa_units_public and its declared dependencies. Uses the original
singular-unit extraction, not the optional lexical correction. No weight export,
external calls, author boundary markers or hand-supplied target expression.
Known weaknesses: adjacent nouns are ambiguous, money units are coarse,
quantities may have missing denominators. Dimension features are soft cues
with learned weights, never exact proof or a hard filter. Scores are signed.
"""
from functools import lru_cache
from collections import Counter
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import torch
import d12xa_units_public as U
B=U.B
ARMS=('bound','typed','earliest','shuffle','no_goal')

def dim(a):
    if a.num is None:return None
    if a.ratio:return ()
    if a.denom==a.num:return ()
    if a.denom is None:return ((a.num,1),)
    return tuple(sorted([(a.num,1),(a.denom,-1)]))
def join(a,b,op):
    known=a is not None and b is not None
    add=op in (0,1)
    match=known and a==b
    cancel=shared=False
    if add:
        out=a if b is None or match else b if a is None else None
    elif known:
        terms=dict(a);sign=1 if op==2 else -1
        for key,exponent in b:
            gain=sign*exponent
            prev=terms.get(key,0)
            cancel=cancel or prev*gain<0
            shared=shared or prev*gain>0
            terms[key]=prev+gain
        out=tuple(sorted((k,n)for k,n in terms.items()if n))
    else:out=None
    flags=(known,match,add and known and not match,add and match,cancel,shared,
           cancel and not shared,out==(),out is not None and len(out)==1,
           out is not None and any(abs(e)>1 for k,e in out),
           out is not None and any(e<0 for k,e in out))
    return out,flags
def hit(d,goal,asked):
    if d is None:return (False,)*5
    common=any(k in goal and e>0 for k,e in d)
    return (common,any(k in goal and e<0 for k,e in d),
            common and len(d)==1 and d[0][1]==1,
            common and asked and any(e<0 for k,e in d),len(d)==0 and asked)
def features(d,goal,asked,p):
    i,j,k,u,v=p
    mid,c1=join(d[i],d[j],u)
    out,c2=join(mid,d[k],v)if v<4 else join(d[k],mid,1 if v==4 else 3)
    return c1+c2+hit(mid,goal,asked)+hit(out,goal,asked)
def bind(t,mode):
    frames,goal,asked=U.extract(t)
    ds=tuple(map(dim,frames))
    if mode=='shuffle':
        import random
        rng=random.Random(int(B.fingerprint(t),16))
        order=list(range(len(frames)))
        while any(i==j for i,j in enumerate(order)):rng.shuffle(order)
        ds=tuple(ds[i]for i in order)
    elif mode=='no_goal':goal,asked=set(),False
    elif mode not in ('typed','earliest'):raise ValueError(mode)
    return ds,goal,asked
@lru_cache(maxsize=1000)
def matrix(t,mode):
    d,g,a=bind(t,mode)
    if len(d)<3:return np.zeros((len(B.lattice(3)),32),dtype=np.float64)
    x=np.asarray([features(d,g,a,p)for p in B.lattice(len(d))],dtype=np.float64)
    if mode=='earliest':x[:,11:22]=0;x[:,27:]=0
    return x
def tests():
    hour=(('hour',1),);money=(('money',1),)
    rate=(('hour',-1),('money',1))
    unitless=()
    for a,b,u,target in [(money,hour,3,rate),(rate,hour,2,money),(money,rate,3,hour),(money,money,3,unitless),
       (money,hour,0,None),(money,money,1,money),(rate,rate,0,rate),(None,hour,1,hour),(None,hour,3,None)]:
        assert join(a,b,u)[0]==target
    assert hit(money,{'money'},False)[2] and hit(rate,{'money'},True)[3]
    for d in [(hour,money,rate),(None,None,money),(unitless,rate,hour)]:
        x,y,z=d
        for op in (0,2):assert join(x,y,op)==join(y,x,op)
        assert features(d,{'money'},False,(0,1,2,2,5))[11:22]==join(z,join(x,y,2)[0],3)[1]
    return 19

def train(T,mode):
    if mode=='bound':return U.fit(T,'bound')
    pack=U.inputs([(t,ns,p)for t,p,ns,y,h in T],'bound',True)
    data=pack[0][2]
    w=[torch.zeros(x.shape[-1],k,dtype=torch.float64,requires_grad=True)for x,k in zip(data,(24,14,10))]
    w.append(torch.zeros(32,dtype=torch.float64,requires_grad=True))
    extras=[torch.as_tensor(np.stack([matrix(T[j][0],mode)for j in ids]))for n,ids,d,y in pack]
    opt=torch.optim.LBFGS(w,max_iter=65,line_search_fn='strong_wolfe')
    def close():
        opt.zero_grad(set_to_none=True)
        loss=2*sum(x.square().sum()for x in w)
        for (n,ids,d,y),q in zip(pack,extras,strict=True):
            z=U.G.forward(d,w,n)+q@w[-1]
            loss=loss+(z.logsumexp(-1)-z.masked_fill(~y,-torch.inf).logsumexp(-1)).sum()
        loss.backward();return loss
    opt.step(close)
    if not all(torch.isfinite(x).all()for x in w):raise ArithmeticError('nonfinite weights')
    return tuple(x.detach()for x in w)
def pair_score(w,t):
    z=U.pair_inputs(t,'bound')@w
    op=z[:,:6]-np.logaddexp.reduce(z[:,:6],axis=1)[:,None]
    direct=z[:,6:]-np.logaddexp.reduce(z[:,6:],axis=1)[:,None]
    pair,label,flag=U.indices(t.count('<n>'))
    return (op[pair,label]+direct[pair,flag]).sum(1)
def predict(w,view,mode):
    z=U.predict(w[:3],view,'bound')
    if mode!='bound':
        z=[s+matrix(t,mode)@w[-1].numpy()for s,(t,ns) in zip(z,view,strict=True)]
    return z


def train_models(T,A,L,arms=ARMS):
    if not set(arms)<=set(ARMS)or 'typed'not in arms:raise ValueError('unsupported arms')
    main=[r for r in T if r[4]is None]
    pair=U.fit_pairs(main+A,L,'bound')
    geom={k:train(T,k)for k in arms}
    return geom,pair,U.fit(T,'legacy')
def outputs(models,view):
    geometry,pair,legacy=models
    if not view:return {k:[]for k in geometry}
    old=U.predict(legacy,view,'legacy')
    local=[U.standard(pair_score(pair,t)) if len(ns)>2 else None for t,ns in view]
    predictions={}
    for k,w in geometry.items():
        scores=predict(w,view,k)
        values=[]
        for (t,ns),base,z,edge in zip(view,old,scores,local,strict=True):
            if edge is None:
                ns=ns+(B.lexical(t),);joint=base
            else:joint=U.standard(z)+edge
            values.append(U.decode(ns,joint[None,:]))
        predictions[k]=values
        matrix.cache_clear()
    return predictions
def predict_text(models,text):
    """Original strict unsigned literal frontend. Uncertified interpretation."""
    try:_,view=U.normalize(text)
    except ValueError:return None
    return outputs(models,[view])['typed'][0]
def replay(train_path,test_path=None):
    if not __debug__:raise RuntimeError('run with active checks')
    tests();T,A,L=U.read(train_path);f,g,_=U.groups(T,A)
    folds=[];totals=Counter()
    for j in range(3):
        tr=[r for r,k in zip(T,f)if k!=j]
        aux=[r for r,k in zip(A,g)if k!=j]
        check=[r for r,k in zip(T,f)if k==j and r[4]is None]
        preds=outputs(train_models(tr,aux,L),[(r[0],r[2])for r in check])
        hits=Counter()
        for name,records in preds.items():
            for r,(p,y) in zip(check,records,strict=True):
                correct=B.ext.key(p)==B.ext.key(r[1])
                if correct and y!=r[3]:raise ArithmeticError('incorrect value')
                hits[name]+=int(correct)
        folds.append(hits);totals.update(hits)
    result=dict(blocked=dict(n=409,folds=folds,totals=totals))
    if test_path is not None:
        raw=test_path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=U.TEST:raise ValueError('expected pinned GSM8K TEST')
        rows=[json.loads(line)for line in raw.splitlines()]
        view=[];idx=[]
        for i,row in enumerate(rows):
            try:_,inp=U.normalize(row['question'])
            except ValueError:continue
            view.append(inp);idx.append(i)
        preds=outputs(train_models(T,A,L),view)
        counts={k:sum(y==B.final(rows[i]['answer'])for i,(p,y)in zip(idx,records,strict=True))for k,records in preds.items()}
        result['strict']=dict(n=len(rows),attempted=len(view),correct=counts)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',type=Path,required=True);p.add_argument('--test',type=Path)
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    print(json.dumps(replay(a.train,a.test),indent=2))

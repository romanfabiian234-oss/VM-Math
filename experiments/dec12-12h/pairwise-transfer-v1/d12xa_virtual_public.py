"""VM-Math two-slot coordinate lifting, frozen research reproduction, signed path.

The input grammar permits 2-6 physical unsigned numbers. For exactly two it
may hypothesize ONE extra quantity from words. It cannot establish whether that
quantity is real or merely a repeated use of an existing value. All hypotheses
are fallible. This is not a general solver and does not change the default model.
Use d12xa_propagation_public and all its declared dependencies. CPU torch,
one thread. --train and --test refer to the original pinned GSM8K JSONL files.
"""
from pathlib import Path
from collections import Counter
import argparse,hashlib,json
import torch
import d12xa_propagation_public as P
import d12xa_units_public as U
from d12xa_pairwise_public import derive
B=U.B
def propose(t):
    if t.count('<n>')!=2:raise ValueError('two-slot contract')
    h=B.lexical(t)
    spans=[k for k,w in enumerate(t)if w in B.KEYWORDS[h].split()]
    if not spans:return h,None,'uncued',()
    k=spans[0];w=t[k]
    if w in ('week','weeks'):kind,tail='calendar',('days','per','week')
    elif w in ('year','years'):kind,tail='calendar',('months','per','year')
    elif w in ('hour','hours','minute','minutes'):
        kind='calendar'
        tail=('seconds','per','minute') if w.startswith('minute')and set(t)&{'second','seconds'}else ('minutes','per','hour')
    elif w in ('pair','pairs','dozen','dozens'):
        kind,tail='container',('items','per',U.canon(w))
    elif w in ('twice','thrice','double','doubled','triple','tripled','quadruple'):
        kind,tail='multiple',('times',)
    elif w in ('half','halves','third','thirds','quarter','quarters','fourth'):
        kind,tail='fraction',('equal','parts',)
    else:
        kind,tail='word',()
    return h,k,kind,tail
def rewrite(t,mode):
    h,k,kind,tail=propose(t)
    keep=tuple(range(3))
    plain=('.', '<n>', '.')
    typed=('.', '<n>', *tail, '.')
    if mode=='blank' or k is None:return t+plain,keep
    if mode=='post':return t+typed,keep
    if mode in ('anchor','wrong','anchor_plain'):
        pos=k
        if mode=='wrong':
            pos=(k+len(t)//2)%len(t)
        before=t[:pos];after=t[pos:]
        tail=()if mode=='anchor_plain'else tail
        z=before+('<n>',)+tail+after
        j=before.count('<n>')
        perm=list(range(2));perm.insert(j,2)
        return z,tuple(perm)
    raise ValueError(mode)
def translate(plan,perm):
    return tuple(perm[k]for k in plan[:3])+tuple(plan[3:])
def lifted(row,mode):
    t,p,ns,y,h=row;z,perm=rewrite(t,mode)
    inv=tuple(perm.index(i)for i in range(3))
    newplan=translate(p,inv)
    assert translate(newplan,perm)==p and z.count('<n>')==3
    values=tuple((ns+(h,))[i]for i in perm)
    assert B.runplan(values,newplan)==y
    return (z,newplan,values,y,None),perm
def physical(row):
    t,p,ns,y,_=row;i,j,k,u,v=p
    root=(3,k,v) if v<4 else (k,3,1 if v==4 else 3)
    return derive(3,((i,j,u),root))
MODES=('blank','post','anchor_plain','wrong','anchor')
def fit(T,A,L,kind):
    if kind=='old':return U.fit(T,'legacy')
    rows=[];graph=dict(L)
    for row in T:
        if row[4]is None:rows.append(row);continue
        r,_=lifted(row,kind)
        assert r[0]not in graph
        rows.append(r);graph[r[0]]=physical(r)
    pair=U.fit_pairs(rows+A,graph,'bound')
    return P.train(rows,'typed'),pair
def predict(model,view,mode):
    if mode=='old':
        z=U.predict(model,view,'legacy')
        return [(B.lexical(t),*U.decode(ns+(B.lexical(t),),v[None,:]))for (t,ns),v in zip(view,z)]
    w,m=model
    views=[];perms=[];hidden=[]
    for t,ns in view:
        z,perm=rewrite(t,mode)
        h,_,_,_=propose(t)
        values=tuple((ns+(h,))[i]for i in perm)
        views.append((z,values));perms.append(perm);hidden.append(h)
    estimates=[]
    for (z,values),perm,h,s in zip(views,perms,hidden,P.predict(w,views,'typed'),strict=True):
        comb=U.standard(s)+U.standard(P.pair_score(m,z))
        p,y=U.decode(values,comb[None,:])
        estimates.append((h,translate(p,perm),y))
    return estimates

def train_model(train_path):
    T,A,L=U.read(train_path)
    return P.train_models(T,A,L,arms=('typed',)),fit(T,A,L,'anchor')
def predict_text(model,text):
    """Return (hypothesized hidden value or None, plan, integer) or None.
    A hidden value is appended to the two ordered visible slots. Plans are
    expressed in this caller order, not the reordered language encoder order.
    """
    try:_,view=U.normalize(text)
    except ValueError:return None
    t,ns=view;physical,two=model
    if len(ns)==2:return predict(two,[view],'anchor')[0]
    p,y=P.outputs(physical,[view])['typed'][0]
    return None,p,y
def replay(train,test=None):
    if not __debug__:raise RuntimeError('run with assertions enabled')
    T,A,L=U.read(train)
    f,g,_=U.groups(T,A)
    folds=[];scores=Counter()
    for j in range(3):
        tr=[r for r,k in zip(T,f)if k!=j];aux=[r for r,k in zip(A,g)if k!=j]
        hold=[r for r,k in zip(T,f)if k==j and r[4]is not None]
        view=[(t,ns)for t,p,ns,y,h in hold]
        c=Counter()
        for k in ('old',*MODES):
            predictions=predict(fit(tr,aux,L,k),view,k)
            P.matrix.cache_clear()
            for r,(h,p,y) in zip(hold,predictions,strict=True):
                success=h==r[4] and B.ext.key(p)==B.ext.key(r[1])
                assert B.runplan(r[2]+(h,),p)==y
                if success:assert y==r[3]
                c[k]+=int(success)
        folds.append(c);scores.update(c)
    result=dict(folds=folds,exact=scores)
    if test is not None:
        data=Path(test).read_bytes()
        if hashlib.sha256(data).hexdigest()!=U.TEST:raise ValueError('expected pinned GSM8K test')
        rows=[json.loads(line)for line in data.splitlines()];view=[];ids=[]
        for j,r in enumerate(rows):
            try:_,pair=U.normalize(r['question'])
            except ValueError:continue
            view.append(pair);ids.append(j)
        physical=P.train_models(T,A,L,arms=('typed',))
        intact=P.outputs(physical,view)['typed']
        small=[j for j,(t,ns)in enumerate(view)if len(ns)==2]
        hits={};twohits={}
        for k in ('old',*MODES):
            m=fit(T,A,L,k)
            pred=predict(m,[view[j]for j in small],k)
            answers=[y for p,y in intact]
            for j,(h,p,y) in zip(small,pred,strict=True):
                assert B.runplan(view[j][1]+(h,),p)==y
                answers[j]=y
            if k=='anchor':
                model=(physical,m)
                for j in small:
                    assert predict_text(model,rows[ids[j]]['question'])[2]==answers[j]
                for j in [i for i,item in enumerate(view)if len(item[1])>2][:8]:
                    assert predict_text(model,rows[ids[j]]['question'])[2]==answers[j]
                for s in ('0.2 per item plus 2 and 3','4 of 50% or 6','An adjustment of -3 then 4 and 5'):
                    assert predict_text(model,s) is None
            flags=[int(v==B.final(rows[i]['answer']))for v,i in zip(answers,ids,strict=True)]
            hits[k]=sum(flags);twohits[k]=sum(flags[j]for j in small)
        result['strict']=dict(total=len(rows),eligible=len(view),correct=hits,two_eligible=len(small),two_correct=twohits)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train',type=Path,required=True);p.add_argument('--test',type=Path)
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    print(json.dumps(replay(a.train,a.test),indent=2))

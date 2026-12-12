"""Training-only permutation-quotient classifier. Unordered operation shape
is coarser than the signed integer function. Predicting a shape does not
select an answer; role inference still comes from the base chart.
"""
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
import torch
import d12xa_operation as O
from d12xa_function_pool import B,U,orbit,triple
from d12a_projection_runtime import execute_all
def group(p):return orbit(triple(p)[1])
ORDER=sorted({group(p)for p in B.lattice(3)})
def cid(p):return ORDER.index(group(p))
@lru_cache(maxsize=4)
def index(n):
    ids=np.array([cid(p)for p in B.lattice(n)])
    for programs in B.eqs(n).values():assert len(set(ids[programs]))==1
    return ids
def learn(train,held,mode):
    m=len(train)
    x=O.matrix([r[0]for r in train],[r[0]for r in held],mode)
    labels=torch.tensor([cid(r[1])for r in train])
    w=torch.zeros((x.shape[1],len(ORDER)),dtype=x.dtype,requires_grad=True)
    opt=torch.optim.LBFGS([w],max_iter=70,line_search_fn='strong_wolfe')
    history=[]
    def closure():
        opt.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(x[:m]@w,labels,reduction='sum')+.25*w[1:].square().sum()+.05*w[0].square().sum()
        loss.backward();history.append(float(loss.detach()));return loss
    opt.step(closure);assert torch.isfinite(w).all()
    return (x[m:]@w.detach()).log_softmax(1).numpy(),B.fingerprint(history)
def score(train,held,cache):
    result={};history={}
    for mode in ('prior','words','bag','ordered'):
        result[mode],history[mode]=learn(train,held,mode)
    # log p(shape|text) - log p(shape) estimates evidence beyond class prior.
    # Since these experts share text, this is NOT a calibrated joint posterior.
    summary=defaultdict(Counter);pairs=[]
    for i,(row,x)in enumerate(zip(held,cache,strict=True)):
        t,p,ns,y,h=row
        n=len(ns);ids=index(n);label=cid(p)
        pred={k:z[i]for k,z in result.items()}
        base=sum(U.standard(s)for s in x)
        values,ok=execute_all(ns)
        energies=dict(path=base,prior=base+pred['prior'][ids],unadjusted=base+pred['ordered'][ids])
        for k in ('ordered','bag','words'):energies[k]=base+(pred[k]-pred['prior'])[ids]
        energies['oracle']=np.where(ids==label,base,-np.inf)
        exact={};winners={}
        for k,z in energies.items():
            j=np.where(ok,z,-np.inf).argmax()
            assert ok[j] and np.isfinite(z[j])
            q=B.lattice(n)[j];correct=B.ext.key(q)==B.ext.key(p)
            if correct:assert values[j]==y
            exact[k]=correct;winners[k]=int(j)
            summary[k].update(n=1,exact=int(correct),shape=int(ids[j]==label),numeric=int(values[j]==y),
                 win=int(correct>exact['path']),loss=int(correct<exact['path']))
        assert exact['oracle']>=exact['path']
        for k,s in pred.items():summary[k]['raw_shape']+=int(s.argmax()==label)
        pairs.append(winners)
    return summary,dict(history=history,prediction_digest=B.fingerprint(pairs),counts=Counter(cid(r[1])for r in train))
def run(src,cache):
    T,A,L=U.read(src);f,g,_=U.groups(T,A)
    total=defaultdict(Counter);folds=[];cursor=0
    for k in range(3):
        tr=[r for r,j in zip(T,f)if j!=k and r[4]is None]
        val=[r for r,j in zip(T,f)if j==k and r[4]is None]
        z=cache[cursor:cursor+len(val)];cursor+=len(val)
        m,s=score(tr,val,z)
        for key,v in m.items():total[key].update(v)
        folds.append(dict(metrics=m,meta=s))
    assert cursor==len(cache)==409 and total['path']['exact']==183
    effect=lambda k:total['ordered']['exact']-total[k]['exact']
    enough=all(effect(k)>=5 and sum(q['metrics']['ordered']['exact']>q['metrics'][k]['exact']for q in folds)>=2 for k in ('path','prior','words','bag','unadjusted'))
    return dict(route='unordered_function_prior_correction',folds=folds,metrics=total,classes=len(ORDER),admit=enough,
       note='Reused grouped TRAIN. Require +5 and 2 positive folds vs path, shape prior, prior-corrected word and bag, unadjusted ordered. Oracle is impossible at inference; full-function exact primary. No external test.')

"""Compose expert terms either before or after signed-domain function pooling.
No test selection: only prior grouped TRAIN predictions. Corrected product
is sum over experts of log-MEAN-exp over a full function's alias programs.
This differs from e.g. the product of unnormalized sums (class-size bias).
"""
from collections import Counter
from functools import lru_cache
import numpy as np
import d12xa_chart_public as C
from d12a_projection_runtime import execute_all
from d12xa_local_marginal import orbit,triple
P=C.P;U=C.U;B=C.B
@lru_cache(maxsize=4)
def index(n):
    ids=np.empty(len(B.lattice(n)),np.int64)
    for i,v in enumerate(B.eqs(n).values()):ids[v]=i
    return ids,np.bincount(ids)
def reduce(n,z):
    ids,size=index(n)
    m=np.full(len(size),-np.inf)
    np.maximum.at(m,ids,z)
    raw=m+np.log(np.bincount(ids,np.exp(z-m[ids])))
    return raw,raw-np.log(size)
def candidate_scores(n,components):
    z=np.asarray([U.standard(s)for s in components])
    joint=z.sum(0)
    ids,size=index(n)
    early,early_mean=reduce(n,joint)
    masses,means=map(np.asarray,zip(*(reduce(n,s)for s in z)))
    return joint,dict(product=means.sum(0),product_biased=masses.sum(0),
        pooled=early,pooled_mean=early_mean,maximum=np.array([joint[v].max()for v in B.eqs(n).values()]))
def diagnostics(row,components):
    t,gold,ns,y,h=row
    n=len(ns);plan=B.lattice(n)
    ids,_=index(n)
    joint,classes=candidate_scores(n,components)
    values,ok=execute_all(ns)
    # Domain and value are constant within each extensional class.
    assert np.all(ok==np.array([ok[v[0]]for v in B.eqs(n).values()])[ids])
    assert np.all(values[ok]==np.array([values[v[0]]for v in B.eqs(n).values()])[ids[ok]])
    choose=lambda s:int(np.where(ok,s,-np.inf).argmax())
    base=choose(joint)
    chosen={'path':base,**{k:choose(s[ids])for k,s in classes.items()}}
    assert ids[chosen['maximum']]==ids[base]
    assert plan[base]==U.decode(ns,joint[None,:])[0]
    assert ids[chosen['pooled']]==ids[plan.index(U.decode(ns,joint[None,:],pooling='function')[0])]
    gold_id=ids[B.eqs(n)[B.ext.key(gold)][0]]
    result={k:(int(ids[j]==gold_id),int(values[j]==y))for k,j in chosen.items()}
    p=plan[base];group='exact'
    if ids[base]!=gold_id:
        if set(p[:3])!=set(gold[:3]):group='support'
        elif B.ext.rational_key(p)==B.ext.rational_key(gold):group='domain_only'
        elif orbit(triple(p)[1])==orbit(triple(gold)[1]):group='permutation'
        else:group='function_shape'
    return result,group
def run(src,save):
    T,A,L=U.read(src);f,g,_=U.groups(T,A)
    fold=[];overall={};errors=Counter();archives=[];times=[]
    for k in range(3):
        tr=[r for r,j in zip(T,f)if j!=k];aux=[r for r,j in zip(A,g)if j!=k]
        val=[r for r,j in zip(T,f)if j==k and r[4]is None]
        view=[(r[0],r[2])for r in val]
        main=C.primary([r for r in tr if r[4]is None],L);support=C.pack(aux,L)
        held=C.primary([(t,None,ns,None,None)for t,ns in view],None,supervised=False)
        geom,pair,_=P.train_models(tr,aux,L,arms=('typed',))
        geom_logits=P.predict(geom['typed'],view,'typed')
        chart=[]
        for seed in C.SEEDS:
            model,path=C.fit_one('detach',seed,main,support)
            times.append(B.fingerprint(path))
            chart.append(C.scores(model,held))
        counters=Counter()
        for i,row in enumerate(val):
            comps=[geom_logits[i],P.pair_score(pair,row[0]),np.mean([s[i]for s in chart],0)]
            metrics,error=diagnostics(row,comps)
            errors[error]+=1
            for key,(correct,num) in metrics.items():
                ref=metrics['path'][0]
                counters[key]+=correct
                overall.setdefault(key,Counter()).update(n=1,exact=correct,numeric=num,wins=correct>ref,losses=correct<ref)
            archives.append(np.stack(comps))
        fold.append(counters)
        P.matrix.cache_clear()
    total=lambda key:overall[key]['exact']
    gate=total('path')==183 and all(total('product')>=total(k)+5 and sum(r['product']>r[k]for r in fold)>=2 for k in ('path','pooled','pooled_mean','product_biased'))
    sha=save(archives)
    return dict(route='function_space_opinion_product',folds=fold,overall=overall,path_partition=errors,archive=sha,
         histories=times,admit=gate,fold_pin=B.fingerprint([f,g]),note='Grouped reused TRAIN. Primary corrected product vs path, pooled, pooled_mean and biased-product; +5 and 2/3 positive folds against each. No deployment or held evaluation.')


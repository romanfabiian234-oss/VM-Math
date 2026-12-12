"""Repeat permutation family test under two fixed groupings with new seeds.
Original 409 examples reused; no change of primary after seeing repeats.
"""
import time
from collections import Counter,defaultdict
import d12xa_orbit_shape as H
from d12xa_map_resplit_v2 import blocked,SPLITS,SEEDS
from d12xa_function_pool import C,B,U,P,np
def holdout(tr,aux,L,val,progress):
    view=[(r[0],r[2])for r in val]
    main=C.primary([r for r in tr if r[4]is None],L);support=C.pack(aux,L)
    held=C.primary([(t,None,ns,None,None)for t,ns in view],None,supervised=False)
    geom,pair,_=P.train_models(tr,aux,L,arms=('typed',))
    geom_logits=P.predict(geom['typed'],view,'typed')
    chart=[];paths=[]
    for s in SEEDS:
        model,path=C.fit_one('detach',s,main,support)
        paths.append(B.fingerprint(path))
        chart.append(C.scores(model,held))
        progress(paths)
    P.matrix.cache_clear()
    return [np.stack([geom_logits[i],P.pair_score(pair,r[0]),np.mean([a[i]for a in chart],0)]) for i,r in enumerate(val)],paths
def run(src,progress,save):
    T,A,L=U.read(src)
    part=[];cache=[]
    for design in SPLITS:
        f,g,meta=blocked(T,A,design)
        total=defaultdict(Counter);folds=[]
        for k in range(3):
            tr=[r for r,j in zip(T,f)if j!=k];aux=[r for r,j in zip(A,g)if j!=k]
            val=[r for r,j in zip(T,f)if j==k and r[4]is None]
            assert not {r[0]for r in val}&{r[0]for r in tr+aux}
            z,paths=holdout(tr,aux,L,val,lambda p:progress(dict(part=part,folds=folds,training=p)))
            cache.extend(z)
            m,s=H.score([r for r in tr if r[4]is None],val,z)
            for key,v in m.items():total[key].update(v)
            folds.append(dict(metrics=m,meta=s,paths=paths))
        assert total['path']['n']==409
        gate=all(total['ordered']['exact']>=total[r]['exact']+3 for r in ('path','bag','words','unadjusted','prior'))
        stable=sum(z['metrics']['ordered']['exact']>z['metrics']['path']['exact']for z in folds)>=2
        part.append(dict(tag=design[0],meta=meta,metrics=total,folds=folds,gate=gate and stable))
    digest=save(cache)
    return dict(route='orbit_repartition',part=part,archive=digest,admit=all(q['gate']for q in part),
      note='Repeated 409 TRAIN, not independent. Require +3 each vs all five controls and >=2/3 positive folds vs path in EACH alternative assignment. No external test.')


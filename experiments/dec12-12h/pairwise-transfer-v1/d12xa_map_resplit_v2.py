import time
"""Confirmatory re-partition check after exploratory TRAIN comparisons.
Same corpus; repeats are not new prompts. No benchmark or challenge evaluation.
"""
from d12xa_whole_maps import C,B,U,P,np,Counter,prepare,fit
SEEDS=(1447,2017,2801)
ARMS=('detach','uniform','alternate')
SPLITS=(('reshuffle',.68,4),('strict',.46,3))
def blocked(T,A,design):
    tag,threshold,width=design
    rows=T+A
    counts=Counter(w for r in T for w in set(r[0]))
    def shingle(row):
        t=['?'if counts[w]<9 else w for w in row[0]]
        return set(zip(*(t[k:]for k in range(width))))
    vec=[shingle(r)for r in rows]
    parent=list(range(len(rows)))
    def find(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    n_edges=0
    for i in range(len(rows)):
        for j in range(i):
            if min(len(vec[i]),len(vec[j]))<threshold*max(len(vec[i]),len(vec[j])):continue
            overlap=len(vec[i]&vec[j])
            if overlap>=threshold*(len(vec[i])+len(vec[j])-overlap):
                a,b=find(i),find(j);parent[max(a,b)]=min(a,b);n_edges+=1
    reps=[find(k)for k in range(len(rows))]
    assignment=[int(B.fingerprint([tag,rows[j][0]]),16)%3 for j in reps]
    return assignment[:len(T)],assignment[len(T):],dict(fingerprint=B.fingerprint(assignment),groups=len(set(reps)),largest=max(Counter(reps).values()),joined_edges=n_edges)

def split(T,A,L,design,progress):
    f,g,meta=blocked(T,A,design)
    times=[];folds=[];total=Counter();perseed={s:Counter()for s in SEEDS}
    for k in range(3):
        tr=[r for r,j in zip(T,f)if j!=k]
        aux=[r for r,j in zip(A,g)if j!=k]
        val=[r for r,j in zip(T,f)if j==k and r[4]is None]
        assert not {r[0]for r in val}&{r[0]for r in tr+aux}
        main,counts=prepare([r for r in tr if r[4] is None],L);b=C.pack(aux,L)
        view=[(r[0],r[2])for r in val]
        held=C.primary([(t,None,ns,None,None)for t,ns in view],None,supervised=False)
        geom,pair,_=P.train_models(tr,aux,L,arms=('typed',))
        ref=[U.standard(z)+U.standard(P.pair_score(pair,t))for z,(t,ns)in zip(P.predict(geom['typed'],view,'typed'),view)]
        def score(z):
            out=[]
            for base,(_,p,ns,y,_),s in zip(ref,val,z,strict=True):
                r,v=U.decode(ns,(base+U.standard(s))[None,:])
                ok=B.ext.key(p)==B.ext.key(r)
                if ok:assert v==y
                out.append((int(ok),int(v==y)))
            return out
        block={}
        for mode in ARMS:
            forecasts=[]
            for seed in SEEDS:
                t0=time.monotonic();model,path=fit(seed,main,b,mode)
                z=C.scores(model,held);forecasts.append(z)
                perseed[seed][mode]+=sum(v[0]for v in score(z))
                times.append(dict(fold=k,arm=mode,seed=seed,loss=B.fingerprint(path),seconds=time.monotonic()-t0))
                progress(dict(tag=design[0],folds=folds,times=times))
            block[mode]=score([np.mean(z,0)for z in zip(*forecasts)])
        perf=Counter({mode:sum(x[0]for x in pred)for mode,pred in block.items()})
        total.update(perf)
        folds.append(dict(fold=k,n=len(val),metrics=perf,scores=block,maps=counts))
        P.matrix.cache_clear()
    assert sum(v['n']for v in folds)==409
    positive=sum(perseed[s]['uniform']>perseed[s]['detach']for s in SEEDS)
    source=total['uniform']>=total['detach']+3 and positive>=2
    return dict(tag=design[0],meta=meta,metrics=total,perseed=perseed,folds=folds,times=times,
        source_pass=source,unique_pass=source and total['uniform']>=total['alternate']+3)
def cv(src,progress):
    T,A,L=U.read(src)
    rows=[]
    for design in SPLITS:
        rows.append(split(T,A,L,design,lambda z:progress(dict(completed=rows,current=z))))
    return dict(route='map_repartition',rows=rows,steps=len(SEEDS)*len(SPLITS)*len(ARMS)*3*C.STEPS,
      vs_source=all(q['source_pass']for q in rows),admit=all(q['unique_pass']for q in rows),
      note='Uniform weight across distinct valid pair maps. Require +3 against source AND single alternate on each new assignment and >=2/3 positive seeds vs source in each. Same 409 reused TRAIN rows; no independent test.')


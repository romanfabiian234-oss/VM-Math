"""Replace supervision of one arbitrary source tree by a disjunction of
whole compatible pair maps. No independently recombined labels. Alternative
arms are source CE, one different but valid tree, and uniform soft CE.
"""
from collections import Counter
from functools import lru_cache
import time
import d12xa_chart_public as C
B=C.B;U=C.U;P=C.P;np=C.np;torch=C.torch;F=C.F
ARMS=('detach','whole','uniform','alternate')
@lru_cache(maxsize=4)
def classes(n):
    pair,op,d,_=C.incidence(n)
    maps=[]
    for r in range(len(pair)):
        t=tuple(sorted(zip(pair[r].tolist(),op[r].tolist(),d[r].tolist())))
        assert len({e[0] for e in t})==3
        maps.append(t)
    return {k:tuple(sorted({maps[i]for i in ids}))for k,ids in B.eqs(n).items()}

def support(rows,ids,labels):
    n=len(rows[ids[0]][2]);table=classes(n)
    spans=[];hist=Counter()
    for j,i in enumerate(ids):
        gold=table[B.ext.key(rows[i][1])]
        source=tuple((h,u,d)for h,(u,d)in enumerate(labels[j].tolist())if u>=0)
        assert source in gold and all(tuple(e[0]for e in m)==tuple(e[0]for e in source)for m in gold)
        # Source first, one alternative next. All sets contain exactly the same
        # three active leaf pairs, so their events are mutually exclusive.
        options=[source]+[g for g in gold if g!=source]
        span=[]
        for option in options:
            span.append([idx for e,u,d in option for idx in (8*e+u,8*e+6+d)])
        spans.append(span);hist[len(span)]+=1
    width=max(hist)
    bank=torch.zeros(len(ids),width,6,dtype=torch.long)
    mask=torch.zeros(len(ids),width,dtype=torch.bool)
    for j,span in enumerate(spans):
        bank[j,:len(span)]=torch.tensor(span);mask[j,:len(span)]=True
    return (bank,mask),hist

def choose(z,which,mode):
    bank,mask=which
    probabilities=torch.cat([a.log_softmax(-1)for a in z.split((6,2),-1)],-1)
    pos=probabilities.flatten(1).gather(1,bank.flatten(1)).reshape_as(bank).sum(-1)
    if mode=='detach':ll=pos[:,0]
    elif mode=='whole':ll=pos.masked_fill(~mask,-torch.inf).logsumexp(-1)
    elif mode=='uniform':ll=(pos*mask).sum(1)/mask.sum(1)
    elif mode=='alternate':ll=pos.gather(1,(mask.sum(1)>1).long()[:,None]).squeeze(1)
    else:raise ValueError(mode)
    return -ll.sum()/3.

def terms(z,y):
    c=torch.stack([F.cross_entropy(p.transpose(1,2),y[:,:,j],ignore_index=-100,reduction='none')
         for j,p in enumerate(z.split((6,2),-1))]).sum(0)
    return (c.sum(1)/y[:,:,0].ne(-100).sum(1).clamp_min(1)).sum()

def prepare(rows,L):
    main=[];hist=Counter()
    for inputs in C.primary(rows,L):
        ids,data,y,maps,q,gold=inputs
        active,h=support(rows,ids,y);hist.update(h)
        z=torch.linspace(-2,2,steps=y.shape[0]*y.shape[1]*8,dtype=torch.float64).reshape(*y.shape[:2],8).requires_grad_()
        old=terms(z,y);src=choose(z,active,'detach')
        assert torch.allclose(old,src,rtol=1e-12,atol=1e-12)
        assert torch.allclose(torch.autograd.grad(old,z)[0],torch.autograd.grad(src,z)[0],rtol=1e-12,atol=1e-12)
        val=choose(z,active,'whole')
        assert val>0 and val<=old+1e-9 and val<=choose(z,active,'uniform')+1e-9
        main.append((inputs,active))
    return main,hist

def fit(seed,main,aux,mode):
    raw=[r for r,s in main]
    if mode=='detach':return C.fit_one('detach',seed,raw,aux)
    model=C.init(raw,'detach',seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.02)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=C.STEPS,eta_min=.0005)
    losses=[]
    for i in range(C.STEPS):
        model.train();opt.zero_grad(set_to_none=True)
        primary=relation=0.;n=m=0
        for (ids,data,y,maps,q,gold),active in main:
            z,g=model(*data)
            logit=C.chart(model,z,g,maps,q)
            primary+=(logit.logsumexp(-1)-logit.masked_fill(~gold,-torch.inf).logsumexp(-1)).sum()
            relation+=choose(z,active,mode);n+=len(ids)
        for ids,data,y in aux:
            z,g=model(*data);relation+=terms(z,y);m+=len(ids)
        loss=primary/n+.50*relation/(n+m)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step();scheduler.step();losses.append(float(loss.detach()))
    return model.eval(),losses

def cv(src,progress):
    start=time.monotonic()
    T,A,L=U.read(src);f,g,meta=U.groups(T,A)
    times=[];folds=[];total=Counter();perseed={s:Counter()for s in C.SEEDS}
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
            for seed in C.SEEDS:
                t0=time.monotonic();model,path=fit(seed,main,b,mode)
                z=C.scores(model,held);forecasts.append(z)
                perseed[seed][mode]+=sum(v[0]for v in score(z))
                times.append(dict(fold=k,arm=mode,seed=seed,loss=B.fingerprint(path),seconds=time.monotonic()-t0))
                progress(dict(folds=folds,times=times))
            block[mode]=score([np.mean(z,0)for z in zip(*forecasts)])
        perf=Counter({mode:sum(x[0]for x in pred)for mode,pred in block.items()})
        total.update(perf)
        folds.append(dict(fold=k,n=len(val),metrics=perf,scores=block,maps=counts))
        P.matrix.cache_clear()
    enough=all(total['whole']>=total[k]+5 and sum(r['metrics']['whole']>r['metrics'][k]for r in folds)>=2 for k in ('detach','alternate','uniform'))
    return dict(route='complete_semantic_map_supervision',folds=folds,metrics=total,perseed=perseed,seconds=time.monotonic()-start,times=times,
        parameters=sum(x.numel()for x in model.parameters()),steps=len(times)*C.STEPS,admit=bool(enough and total['detach']==183),
        note='Reused TRAIN only; +5 and 2/3 positive folds vs each of detach, alternate, uniform with detach replication at 183. No deployed changes.')


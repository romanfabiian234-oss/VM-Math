"""Full-function auxiliary training on THREE assigned leaves, not final labels.
Old detached chart remains the inference network; no gold subset at test.
Donor control matches target function up to slot permutation. Erase
document+goal channels in all auxiliary arms (local y is intermediate).
"""
from collections import defaultdict,Counter
from itertools import permutations
from functools import lru_cache
from pathlib import Path
import time,hashlib,json,random
import d12xa_intermediate as I
C=I.C;B=I.B;U=I.U;P=C.P;torch=C.torch;F=C.F;np=C.np
ARMS=('detach','local','donor','rotate')
PIN='c27250c47b32155de4394ff3d8b2f1aafa8ca1664425014a0020fb53210d96e3'

def triple(p):
    slots=tuple(sorted(p[:3]))
    return slots,tuple(slots.index(i)for i in p[:3])+p[3:]
@lru_cache(maxsize=144)
def orbit(p):
    cls=B.eqs(3)
    return min(min(cls[B.ext.key(tuple(q[i]for i in p[:3])+p[3:])]) for q in permutations(range(3)))
def donors(main,extra):
    pool=defaultdict(list)
    for r in main:pool[orbit(triple(r[1])[1])].append(r)
    rng=random.Random(1700)
    x=[];repeated=[];exact=0
    for r in extra:
        p=triple(r[1])[1];options=pool[orbit(p)]
        if not options:continue
        like=[z for z in options if B.ext.key(triple(z[1])[1])==B.ext.key(p)]
        donor=rng.choice(like or options)
        exact+=bool(like)
        x.append(r);repeated.append(donor)
    return x,repeated,dict(available=len(extra),matched=len(x),identical_function=exact,
                           distinct_donor=len(set(v[0]for v in repeated)))
def pack(rows,rotation=False):
    assert rows
    doc=[];nodes=[];pairs=[];target=torch.zeros(len(rows),144,dtype=torch.bool)
    i,j=torch.tensor([(0,1),(0,2),(1,2),(1,0),(2,0),(2,1)]).T
    for idx,(t,p,ns,y,h) in enumerate(rows):
        assert h is None and len(ns)>=3
        slots,q=triple(p)
        target[idx,B.eqs(3)[B.ext.key(q)]]=True
        if rotation:
            shift=1+int(B.fingerprint(t),16)%2
            slots=slots[shift:]+slots[:shift]
        d,x,r=U.cue(t,'bound')
        doc.append([0]*len(d))
        assert len(x[0])==57 and len(r[0])==43
        # Positional 7, goal-only 5, remaining properties 32,
        # unit-goal 3; relation prefix 3 then common-goal at offset 3.
        nodes.append([[0]*12+x[z][12:44]+[0]*3+x[z][47:]for z in slots])
        row=[]
        for a,b in zip(i.tolist(),j.tolist()):
            v=r[slots[a]*len(ns)+slots[b]]
            row.append(v[:3]+v[3:6]+[0]+v[7:])
        pairs.append(row)
    inp=tuple(torch.tensor(a,dtype=torch.float32)for a in (doc,nodes,pairs))+(i,j)
    return inp,target,C.incidence(3)
def local_loss(model,packet):
    inp,gold,(pair,op,d,_)=packet
    z,_=model(*inp)
    a,b=z.split((6,2),-1)
    s=(F.log_softmax(a,-1)[:,pair,op]+F.log_softmax(b,-1)[:,pair,d]).sum(2)
    return (s.logsumexp(-1)-s.masked_fill(~gold,-torch.inf).logsumexp(-1)).mean()
def fit(seed,main,aux,packet):
    if packet is None:return C.fit_one('detach',seed,main,aux)
    model=C.init(main,'detach',seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.02)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=C.STEPS,eta_min=.0005)
    losses=[]
    for i in range(C.STEPS):
        model.train();opt.zero_grad(set_to_none=True)
        actual,relation=C.losses(model,main,aux)
        # Local loss uses dropout off; main trajectories consume the same RNG.
        model.eval()
        add=local_loss(model,packet)
        loss=actual+.5*relation+.20*add
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step();scheduler.step()
        losses.append((float(loss.detach()),float(add.detach())))
    return model.eval(),losses
def prepare(tr,aux,L,X):
    main=[r for r in tr if r[4] is None]
    x,repeat,counts=donors(main,X)
    assert len(x)>=.80*len(X)
    packs=dict(detach=None,local=pack(x),rotate=pack(x,True),donor=pack(repeat))
    assert torch.equal(packs['local'][1],packs['rotate'][1])
    assert torch.equal(packs['local'][1].sum(1),packs['donor'][1].sum(1))
    return C.primary(main,L),C.pack(aux,L),packs,counts
def cv(src,progress):
    start=time.monotonic()
    T,A,L,f,g,X,M,H,meta=I.inventory(src)
    assert B.fingerprint([X,M,H])==PIN
    times=[];folds=[];total=Counter();perseed={s:Counter()for s in C.SEEDS}
    for k in range(3):
        tr=[r for r,j in zip(T,f)if j!=k]
        aux=[r for r,j in zip(A,g)if j!=k]
        extra=[r for r,m,j in zip(X,M,H)if j!=k and not m[1]]
        val=[r for r,j in zip(T,f)if j==k and r[4]is None]
        assert not {r[0]for r in val}&{r[0]for r in tr+aux+extra}
        main,b,packs,counts=prepare(tr,aux,L,extra)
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
                t0=time.monotonic();model,path=fit(seed,main,b,packs[mode])
                z=C.scores(model,held);forecasts.append(z)
                perseed[seed][mode]+=sum(v[0]for v in score(z))
                times.append(dict(fold=k,arm=mode,seed=seed,loss=B.fingerprint(path),seconds=time.monotonic()-t0))
                progress(dict(folds=folds,times=times))
            block[mode]=score([np.mean(z,0)for z in zip(*forecasts)])
        perf=Counter({mode:sum(x[0]for x in pred)for mode,pred in block.items()})
        total.update(perf)
        folds.append(dict(fold=k,n=len(val),metrics=perf,scores=block,donor=counts))
        P.matrix.cache_clear()
    enough=all(total['local']>=total[k]+5 and sum(r['metrics']['local']>r['metrics'][k]for r in folds)>=2 for k in ('detach','rotate','donor'))
    return dict(route='intermediate_function_marginal',folds=folds,metrics=total,perseed=perseed,seconds=time.monotonic()-start,times=times,
        parameters=sum(x.numel()for x in model.parameters()),steps=len(times)*C.STEPS,admit=bool(enough and total['detach']==183),
        note='Reused TRAIN only; +5 and 2/3 positive folds vs each of detach, donor, rotate with detach replication at 183. No deployed changes.')


"""Fixed four-term additive calibration after honest nested cross-fitting.
Do not infer transfer from the calibration alone. Prospective TRAIN gates.
"""
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import json,argparse
import d12xar_nested_features as F
K=F.K;D=F.D;S=F.S;H=F.H;U=F.U;B=F.B;C=K.C;np=K.np;torch=K.torch
REG=.01
ANCHORS=('base','endpoint','repeat')
CONTROLS=(*ANCHORS,'root','null')
SIBLINGS=('repeated_source','unmasked','uniform')
FITTED=('root','null','candidate',*SIBLINGS)
LOCK='d89ba56e58a38233d6ae27ebea2a23ec119a98b4d11e3f2942f6b40b3f798676'
load=K.load;SEEDS=K.SEEDS
def frozen_chart(folder,k,held):
    key='d12xar-context-cv2'
    path=folder/(key+'.json')
    assert H.digest(path)=='1f60140bc11cf7f05e2e5f614ad8818818aa00fd2bd4fb1edd0fe5cc68e6b330'
    meta=json.loads(path.read_bytes())['artifacts'];name=key+f'-f{k}'
    old=load(folder,name+'-base',meta)
    reference=load(folder,name+'-decisions',meta)['base']
    features=C.primary([(t,None,x,None,None)for t,p,x,y,h in held],None,supervised=False)
    nets=[]
    for i,seed in enumerate(SEEDS):
        net=C.init(features,'detach',seed);net.load_state_dict({a[2:]:torch.from_numpy(b)for a,b in old.items()if a.startswith(str(i)+'_')},strict=True)
        nets.append(net.eval())
    g=dict(typed=[torch.from_numpy(old[f'geometry_{j}'])for j in range(4)])
    bank=H.heterogeneous([(r[0],r[2])for r in held],g,old['edge'],nets)
    z=bank['primary']
    for j,textscores in enumerate([bank[str(s)]for s in SEEDS]+[z]):
        for i,(r,a)in enumerate(zip(held,textscores,strict=True)):
            q,y=U.decode(r[2],a[None,:])
            assert tuple(reference[j,i,3:].tolist())==q
    return bank

@lru_cache(None)
def recipes(n):
    end=np.asarray([D.LAST[p[4]]for p in B.lattice(n)])
    route=np.asarray([6*p[3]+p[4]for p in B.lattice(n)])
    return end,route
def design(n,inputs,j,arm):
    end,route=recipes(n)
    output=[]
    s=inputs['repeat'if arm=='repeated_source'else'endpoint'][j,end]
    output.extend((U.standard(s),s-s.mean()))
    if arm!='root':
        z=inputs['null'if arm=='null'else'joint'][j,route]
        output.extend((U.standard(z),z-z.mean()))
    return np.stack(output,axis=1)
def anchor(z,inputs,j,n,arm):
    if arm=='base':return z
    return z+K.VOTE*U.standard(inputs[arm][j,recipes(n)[0]])
def records(spec,d,meta,k,outer):
    tr,ph,aux,orig,held,labels=F.split(spec,k,outer)
    pin=B.fingerprint([tr,aux,orig,[r[0]for r in held],labels])
    assert pin==next(v['pin']for v in meta['inventory']if v['fold']==k and v['outer']==outer)
    packet=K.load(d,'d12xar-nested-features-'+('outer'if outer else'inner')+str(k),meta['packs'])
    return held,labels,packet
def inner(spec,d,meta,k):
    chunks=[];texts=set();audit=[]
    for donor in range(3):
        if donor==k:continue
        rows,labels,state=records(spec,d,meta,donor,False)
        assert labels==state['marks'].tolist()
        dest=3-k-donor;assert dest not in (k,donor)
        count=0
        for j,(item,fold)in enumerate(zip(rows,labels,strict=True)):
            if fold!=dest:continue
            t,p,x,y,h=item;assert t not in texts;texts.add(t)
            z=state['chart_primary'][state['cut'][j]:state['cut'][j+1]]
            legal=np.asarray([B.runplan(x,q)is not None for q in B.lattice(len(x))])
            gold=np.zeros(len(z),dtype=bool);gold[B.eqs(len(x))[B.ext.key(p)]]=True
            assert legal.shape==gold.shape and legal[gold].all()
            chunks.append((len(x),z,legal,gold,state,j));count+=1
        audit.append(dict(excluded=k,fit=donor,evaluate=dest,n=count))
    expected={r[0]for r,f in zip(spec[0],spec[3])if f!=k and r[4]is None}
    assert texts==expected
    return chunks,audit
def soft(z):
    v=np.max(z,axis=1)
    s=np.exp(z-v[:,None]);a=s.sum(1)
    return s/a[:,None],np.log(a)+v
def train(data,arm):
    n=len(data);p=2 if arm=='root'else 4
    x=[design(m,state,j,arm)for m,z,legal,gold,state,j in data]
    scale=np.sqrt(np.mean([np.mean(v*v,axis=0)for v in x],axis=0));assert (scale>0).all()
    groups=defaultdict(list)
    for v,(m,z,legal,gold,state,j)in zip(x,data):groups[m].append((v/scale,z,legal,gold))
    blocks=[]
    for group in groups.values():
        a,z,legal,gold=map(np.asarray,zip(*group))
        target=gold/gold.sum(1)[:,None]if arm=='uniform'else soft(np.where(gold,z,-np.inf))[0]
        assert np.max(np.abs(target.sum(1)-1))<1e-10 and np.all(target[~gold]==0)
        blocks.append((a,z,np.ones_like(legal)if arm=='unmasked'else legal,target))
    def objective(w):
        loss=0.;g=np.zeros(p);h=np.zeros((p,p))
        for a,z,legal,target in blocks:
            q=z+a@w
            prob,norm=soft(np.where(legal,q,-np.inf))
            loss+=(norm-(q*target).sum(1)).sum()
            g+=np.einsum('nbp,nb->p',a,prob-target)
            mu=np.einsum('nbp,nb->np',a,prob)
            h+=a.reshape(-1,p).T@(a*prob[:,:,None]).reshape(-1,p)-mu.T@mu
        return loss/n+REG*w@w/2,g/n+REG*w,h/n+REG*np.eye(p)
    w=np.zeros(p)
    initial,g,h=objective(w)
    for i in range(p):
        e=np.eye(p)[i]*1e-5
        assert abs((objective(e)[0]-objective(-e)[0])/2e-5-g[i])<1e-6
        assert np.max(np.abs((objective(e)[1]-objective(-e)[1])/2e-5-h[:,i]))<1e-5
    for step in range(60):
        current,g,h=objective(w)
        assert np.linalg.eigvalsh(h).min()>REG*.999
        if np.linalg.norm(g)<1e-7:break
        v=np.linalg.solve(h,g);a=1.
        while objective(w-a*v)[0]>current-.001*a*(g@v)+1e-13:
            a*=.5
            assert a>1e-10
        w-=a*v
    assert np.linalg.norm(g)<1e-7 and current<=initial+1e-10
    return w/scale,dict(coef=w.tolist(),scale=scale.tolist(),start=float(initial),end=float(current),norm=float(np.linalg.norm(g)),steps=step)
def run(src,out):
    H.J.setup()
    d=out.parent;path=d/'d12xar-nested-features.json'
    assert H.digest(path)==LOCK
    meta=json.loads(path.read_bytes());spec=F.source(src);payload=H.R.setup()
    totals=defaultdict(Counter);folds=[];coefficients=[];pins={};start=H.utc();splits=[]
    for k in range(3):
        data,info=inner(spec,d,meta,k);splits.extend(info)
        fits={arm:train(data,arm)for arm in FITTED}
        coefficients.append({arm:rec for arm,(w,rec)in fits.items()})
        test,labels,state=records(spec,d,meta,k,True)
        bank=frozen_chart(d,k,test)
        record={};packet={}
        for arm in (*ANCHORS,*FITTED):
            bump=[design(len(r[2]),state,j,arm)@fits[arm][0]if arm in fits else
                    anchor(np.zeros(len(bank['primary'][j])),state,j,len(r[2]),arm)for j,r in enumerate(test)]
            z=[v+b for v,b in zip(bank['primary'],bump)]
            dec,stats=H.one_score(test,payload,z)
            if arm in ('candidate','base'):
                for seed in SEEDS:
                    n=0
                    for r,v,b in zip(test,bank[str(seed)],bump):
                        q=U.decode(r[2],(v+b)[None,:])[0]
                        n+=B.ext.key(q)==B.ext.key(r[1])
                    stats[str(seed)]=n
            record[arm]=stats;totals[arm].update(stats)
            packet[arm]=np.asarray(dec,dtype=np.int64)
        pairs={}
        for arm,scores in packet.items():
            diff=packet['candidate'][:,0]-scores[:,0]
            pairs[arm]=dict(win=int(sum(diff>0)),loss=int(sum(diff<0)))
        record['pairs']=pairs;folds.append(record)
        for arm,(w,rec)in fits.items():packet[arm+'_tilt']=w
        pins[k]=H.write_tensors(d,out.stem+f'-f{k}',packet)
        F.P.matrix.cache_clear()
    assert [totals[q]['exact']for q in ANCHORS]==[185,194,195]
    assert [totals['base'][str(s)]for s in SEEDS]==[183,184,185]
    c=totals['candidate']
    checks={'absolute':c['exact']>=200,'stable':c['stable']>=167,'seeds':all(c[str(s)]>=totals['base'][str(s)]for s in SEEDS)}
    for a in CONTROLS:checks[a]=c['exact']>=totals[a]['exact']+5 and sum(f['candidate']['exact']>f[a]['exact']for f in folds)>=2
    return dict(route='nested_tilt_calibration',source_sha=H.digest(Path(__file__)),inputs=LOCK,start=start,end=H.utc(),
        folds=folds,totals=dict(totals),gates=checks,admit=all(checks.values()),reg=REG,splits=splits,coefficients=coefficients,pins=pins,
        limits='TRAIN reuse. All teachers, inner predictions and calibration targets exclude the outer evaluation fold; global text-only decontamination preserved. Soft target over exact aliases is the fixed old chart distribution conditioned on correctness. Convex regularized cross-entropy equals KL up to the teacher constant. Legal-vs-unmasked, repeated-source and uniform-exact-alias variants diagnostic only. One tilt per outer fold shared across three seed components and their ensemble.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=1);p.add_argument('--train',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();result=run(a.train,a.out)
    with a.out.open('x')as f:json.dump(result,f,sort_keys=True,indent=2)

"""Single preregistered blocked-TRAIN comparison with exact robustness tests.

All arms and thresholds are fixed before examining fold-held predictions.
The current partition is a reused developer resource, not a validation test.
State files and detailed predictions are local and not distributed.
"""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import argparse,datetime,json,platform,time,sys
import d12xar_context_reader as J
import d12xar_colegal_chart as R
B=J.B;U=J.U;W=J.W;C=W.C;P=W.P;torch=J.torch;np=J.np
VOTE=.75
RANK=[54,66,68]
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(p):return sha256(p.read_bytes()).hexdigest()
def rollout_base(train,rows,aux,L,progress):
    main,_=W.prepare(rows,L);support=C.pack(aux,L)
    geom,pair,_=P.train_models(train,aux,L,arms=('typed',))
    nets=[]
    for seed in J.SEEDS:
        model,loss=W.fit(seed,main,support,'alternate')
        nets.append(model);progress('base',seed,loss)
    return geom,pair,nets
def data_hash(d):
    return {k:sha256(np.ascontiguousarray(v).tobytes()).hexdigest()for k,v in d.items()}
def write_tensors(folder,name,tensors):
    p=folder/(name+'.private.npz')
    if any(a.dtype.hasobject for a in tensors.values()):raise ValueError('non-numeric state')
    with p.open('xb')as f:np.savez(f,**tensors)
    pins=data_hash(tensors)
    with np.load(p,allow_pickle=False)as held:
        assert set(held.files)==set(tensors)
        assert all(np.array_equal(v,held[k])for k,v in tensors.items())
    return dict(file=digest(p),tensor_hash=B.fingerprint(pins),n=len(pins),data_bytes=p.stat().st_size)
def state(net):
    return {k:v.detach().cpu().numpy()for k,v in net.state_dict().items()}
def chart_state(folder,prefix,base):
    g,pair,models=base
    d={f'geometry_{i}':x.detach().cpu().numpy()for i,x in enumerate(g['typed'])}
    d['edge']=pair
    for j,m in enumerate(models):
        d.update({f'{j}_{k}':v for k,v in state(m).items()})
    return write_tensors(folder,prefix+'-base',d)
def heterogeneous(view,geom,pair,nets):
    # C.scores supports varying arity; stack only across equal-length
    # paths belonging to the SAME text. R.chart is triple-only.
    held=C.primary([(t,None,x,None,None)for t,x in view],None,supervised=False)
    b=[U.standard(z)+U.standard(P.pair_score(pair,t))for z,(t,x)in zip(P.predict(geom['typed'],view,'typed'),view)]
    per=[C.scores(net,held)for net in nets]
    mean=[np.mean(v,axis=0)for v in zip(*per)]
    return {s:[a+U.standard(z)for a,z in zip(b,layer,strict=True)]
        for s,layer in zip([str(s)for s in J.SEEDS]+['primary'],per+[mean],strict=True)}
def one_score(test,payload,lines):
    output=[];metrics=Counter()
    for (_,p,x,y,_),z in zip(test,lines,strict=True):
        q,v=U.decode(x,z[None,:])
        hit=B.ext.key(q)==B.ext.key(p)
        assert not hit or v==y
        robust=-1
        if len(x)==3 and min(x)>0 and len(set(x))==3:
            check,w=R.certify(payload,x,p,z)
            robust=check['certified'];assert hit==bool(check['original'])
            metrics.update(eligible=1,stable=robust)
        output.append([int(hit),int(v==y),int(robust),*map(int,q)])
        metrics.update(total=1,exact=hit,numeric=v==y)
    return output,dict(metrics)
def run(src,path,update):
    start=utc();J.setup()
    local=path.parent;job=path.stem
    specs=J.source(src);payload=R.setup()
    source_hashes={q.__name__:digest(Path(q.__file__))for q in (J,J.D,R,R.D,R.D.C,R.D.C.Q,R.D.E,B,U,W,C,P)}
    runtime=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
        cpu_threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),deterministic=torch.are_deterministic_algorithms_enabled())
    threshold=dict(minimum=193,delta_per_control=5,robust=161,positive_folds=2,paired_seed_floor=True,vote=VOTE,
        label='component learned from all 558 additional first actions and correctly anchored tokens')
    logs=[];folds=[];totals={};packs={}
    def pulse():
        update(dict(start=start,utc=utc(),fits=logs,artifacts=packs,inputs=J.PIN,sources=source_hashes,threshold=threshold,runtime=runtime))
    pulse()
    for k in range(3):
        train,rows,aux,first,X,test=J.split(specs,k)
        prefix=job+f'-f{k}'
        def progress(arm,seed,history):
            logs.append([k,arm,seed,B.fingerprint(history),utc()]);pulse()
        base=rollout_base(train,rows,aux,specs[2],progress)
        packs[prefix+'-base']=chart_state(local,prefix,base)
        view=[(t,x)for t,p,x,y,h in test]
        base_scores=heterogeneous(view,*base)
        bank=[base_scores[str(s)]for s in J.SEEDS]+[base_scores['primary']]
        baseline=[one_score(test,payload,z)for z in bank]
        fold={'k':k,'base':[d for out,d in baseline]}
        scores_raw={'base':np.asarray([a for a,c in baseline],dtype=np.int32)}
        packed=J.data(rows,first,X)
        # Fold-local vocabulary is deterministic from source, never test.
        fold['vocab']=B.fingerprint(packed['v'])
        held=[t for t,x in view]
        for arm in J.ARMS:
            old=[];reader=[];fuse=[]
            for j,seed in enumerate(J.SEEDS):
                model,history,miss=J.fit(packed,seed,arm)
                key=prefix+f'-{arm}-{seed}'
                packets=state(model)
                packs[key]=write_tensors(local,key,packets)
                raw=J.predict(model,packed['v'],arm,held)
                # Explicit output pins for each accepted state; guard against
                # accidentally replacing an archive with a different rerun.
                packs[key]['fixture']=sha256(b''.join(z.tobytes()for z in raw)).hexdigest()
                packs[key]['donor_arity_mismatch']=int(miss)if arm=='repeat'else 0
                reader.append(raw)
                progress(arm,seed,history)
            reader.append([np.mean(q,0)for q in zip(*reader)])
            for plain,learned in zip(bank,reader,strict=True):
                fuse.append([b+VOTE*U.standard(r)for b,r in zip(plain,learned,strict=True)])
            paired=[one_score(test,payload,z)for z in fuse]
            fold[arm]=[u for a,u in paired]
            scores_raw[arm]=np.asarray([a for a,u in paired],dtype=np.int32)
            fold[arm+'_standalone']=one_score(test,payload,reader[-1])[1]
        packs[prefix+'-decisions']=write_tensors(local,prefix+'-decisions',scores_raw)
        fold['deltas']={}
        for method,y in scores_raw.items():
            totals.setdefault(method,[Counter()for _ in range(4)])
            for j,val in enumerate(fold[method]):totals[method][j].update(val)
            diff=scores_raw['context'][-1,:,0]-y[-1,:,0]
            fold['deltas'][method]=dict(wins=int((diff>0).sum()),losses=int((diff<0).sum()))
        folds.append(fold)
        P.matrix.cache_clear();pulse()
    assert [v['exact']for v in totals['base']]==[183,184,185,185]
    assert totals['base'][-1]['stable']==156
    assert len(logs)==45
    target=totals['context']
    criteria=dict(exact=target[-1]['exact']>=193,robust=target[-1]['stable']>=161,
        per_seed=all(a['exact']>=b['exact']for a,b in zip(target[:3],totals['base'][:3])),
        two_rank_folds=sum(f['context'][-1]['exact']>r for f,r in zip(folds,RANK))>=2)
    for a in ['base','repeat','scrambled','misbind']:
        criteria[a]=target[-1]['exact']>=totals[a][-1]['exact']+5 and sum(f['context'][-1]['exact']>f[a][-1]['exact']for f in folds)>=2
    return dict(route='contextual_role_reader',source_sha=digest(Path(__file__)),seeds=J.SEEDS,reader_steps=J.STEPS,
        base_steps=C.STEPS,arms=J.ARMS,threshold=threshold,fit_count=len(logs),history_hash=B.fingerprint(logs),
        artifacts=packs,source_hashes=source_hashes,runtime=runtime,counts=specs[-1],folds=folds,totals=totals,
        checks=criteria,admit=all(criteria.values()),start=start,end=utc(),
        limits='Exposed TRAIN only, no official TEST. Each vector is three seeds followed by the ensemble. Paired architecture controls identical updates and seeds. Extra-action shuffle preserves arity-specific complete label histograms, not arithmetic validity, and is a null control only. Repeat preserves action operation and matches arity when available; fallback count reported per fold. Misbind permutes contextual slot anchors only. Stability conditional on exact referent function being defined; not semantic certification for unseen language.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=1);p.add_argument('--out',type=Path,required=True);p.add_argument('--train',type=Path,required=True)
    a=p.parse_args()
    def update(d):
        q=a.out.with_suffix('.progress.json');tmp=q.with_suffix('.partial')
        tmp.write_text(json.dumps(d,sort_keys=True,indent=2));tmp.replace(q)
    result=run(a.train,a.out,update)
    with a.out.open('x')as f:json.dump(result,f,indent=2,sort_keys=True)

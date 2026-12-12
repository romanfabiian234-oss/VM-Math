"""Re-run compact-operator checks using local natural-operator refit receipts.

This adapter never fetches a corpus or writes, distributes or caches a
model. The benchmark compares unguarded layouts. Near-tie recovery is
tested separately. Predictions belong to a TRAIN diagnostic, not TEST.
"""
import argparse,json,gc
from pathlib import Path
from time import perf_counter,process_time
from collections import Counter,defaultdict
from statistics import median
import d12xar_refit as R
import d12xar_postings_guard as D
M=D.M;H=D.H;K=D.K;U=D.U;N=D.N;B=D.B;np=D.np;torch=D.torch;C=N.C;P=K.P

def clear():
    P.matrix.cache_clear();U.extract.cache_clear();U.pair_inputs.cache_clear()
def begin(src,d):
    if H.digest(src)!=B.SHA['train']:raise ValueError('requires original pinned TRAIN')
    for key in R.STAGES:R.verify(d,key)
    R.configure(d,'nested-tilt')
    return N.F.source(src)
def fitted(spec,d,k):
    if type(k)is not int or not 0<=k<=2:raise ValueError('choose one fixed training fold')
    meta=R.verify(d,'nested-tilt');name='d12xar-nested-tilt-f'+str(k)
    pack=K.load(d,name,{name:meta['pins'][str(k)]})
    training=N.F.split(spec,k,True)
    tr,ph,aux,orig,held,labels=training
    _,_,state=N.records(spec,d,R.verify(d,'nested-features'),k,True)
    bundle,record=R.recover(d,k)
    prefix='endpoint_713_';X=spec[-1]
    assert np.array_equal(np.arange(len(orig)+len(X)),bundle[prefix+'ids'])
    e=[r[0]for r in orig+X];g=[r[0]for r in ph]
    assert not {row[0]for row in held}&set(e+g)
    a=M.Postings(e,bundle[prefix+'w'],bundle[prefix+'center'])
    b=M.Postings(g,state['joint_w'],state['joint_mu'])
    assert len(a.lookup)==record['vocab']
    params=K.load(d,'d12xar-context-cv2-f'+str(k)+'-base',R.verify(d,'context-cv2')['artifacts'])
    return (language(params),(a,b),pack['candidate_tilt']),held,(state,pack['candidate'])
def compare(spec,src,d):
    out={a:Counter()for a in ['fold','32','single']};total=Counter()
    proof=controls();c=guard_controls()
    for k in range(3):
        state,held,(features,old)=fitted(spec,d,k)
        scores=R.frozen_chart(d,k,held)['primary']
        bank=[z+N.design(len(r[2]),features,j,'candidate')@state[2]for j,(z,r)in enumerate(zip(scores,held,strict=True))]
        view=[(r[0],r[2])for r in held]
        for mode,size in (('fold',len(view)),('32',32),('single',1)):
            new=sum([M.logits(view[i:i+size],*state)for i in range(0,len(view),size)],[])
            for (_,x),z,q in zip(view,bank,new,strict=True):check(z,q,x,out[mode])
        for text,ref,(_,x)in zip(raw_inputs(src,held),old,view,strict=True):
            result=D.inspect(text,state)
            if result is None:
                try:U.normalize(text)
                except ValueError:total.update(refused=1);continue
                raise ValueError('unexpected rejection')
            (plan,y),used=result
            total.update(received=1,changed=bool(plan!=tuple(ref[3:])),fallback=used)
        # Dense oracle for one genuine singleton per fold. Never export its state.
        t,x=view[0];_,ph,_,orig,_,_=N.F.split(spec,k,True)
        for index,support in zip(state[1],(orig+spec[-1],ph),strict=True):
            matrix,m=K.kernel([r[0]for r in support],[t]);assert m==len(index.lookup)
            expected=(matrix[-1:,:-1]@torch.from_numpy(index.w)+torch.from_numpy(index.b))[0].numpy()
            del matrix
            assert np.array_equal(expected,D.dense_output(index,K.feat(t)))
            total.update(dense_equal=1)
    return dict(stats=out,strict=total,controls=proof,guard_controls=c)
def language(tr):
    geo=dict(typed=[torch.from_numpy(tr[f'geometry_{i}'])for i in range(4)])
    models=[]
    for i in range(3):
        weights={name[2:]:torch.from_numpy(w)for name,w in tr.items()if name.startswith(str(i)+'_')}
        m=C.Messages([weights[n+'.weight'].shape[1]for n in ('doc','nodes','links')],'detach')
        m.load_state_dict(weights,strict=True);models.append(m.eval())
    return geo,tr['edge'],models
def order(n,z):
    # Only the prefix through first always-defined path matters.
    assert np.isfinite(z).all()
    plans=B.lattice(n)
    out=[]
    for i in np.argsort(-z,kind='stable'):
        out.append(int(i))
        if plans[i][3]!=3 and plans[i][4]not in (3,5):return out
    raise ValueError('no total plan')
def gap(z,x):
    scores=[s for p,s in zip(B.lattice(len(x)),z)if B.runplan(x,p)is not None]
    a,b=np.partition(scores,-2)[-2:]
    return float(b-a)
def check(z,q,x,stats):
    n=len(x);p=order(n,z);r=order(n,q)
    stats.update(n=1,all_paths_same=int(np.array_equal(np.argsort(-z,kind='stable'),np.argsort(-q,kind='stable'))),
      all_assignments_certified=p==r,point_equal=U.decode(x,z[None,:])==U.decode(x,q[None,:]),
      one_step_certified=len(p)==1,near_tie=gap(q,x)<=1.e-5,
      separated=bool(gap(q,x)>2*np.abs(z-q).max()))
    stats['max_prefix']=max(stats['max_prefix'],len(p))
    stats['max_drift']=max(stats['max_drift'],float(np.abs(z-q).max()))
    stats['min_legal_gap']=min(stats.get('min_legal_gap',1.e9),gap(q,x))
    if len(p)!=1 or len(r)!=1:
        stats['nontrivial_prefix_equal']+=p==r
def controls():
    plans=B.lattice(3)
    i=plans.index((0,1,2,3,0));j=plans.index((0,1,2,0,0));k=plans.index((0,1,2,0,1))
    high=np.zeros(len(plans));high[i]=3.;high[j]=1.;high[k]=0.9
    low=high.copy();low[k]=0.91;low[-1]=0.80
    assert order(3,high)==order(3,low)==[i,j]
    source=(2,1,3);changed=(1,2,3)
    alt=high.copy();alt[k]=1.1
    assert order(3,alt)!=order(3,high)
    dec=lambda x,z:U.decode(x,z[None,:])
    assert dec(source,alt)==dec(source,high)and dec(changed,alt)!=dec(changed,high)
    tie=high.copy();tie[k]=1.
    assert dec(changed,tie)[0]==plans[j]and gap(tie,changed)==0.
    shifted=tie.copy();shifted[k]=np.nextafter(1.,np.inf)
    assert dec(changed,tie)!=dec(changed,shifted)and 0<gap(shifted,changed)<1.e-10
    return dict(earlier_total_shields_lower=True,changed_at_other_world=True,first_path_tie=True,one_ulp_flip=True)
def guard_controls():
    grid=B.lattice(3);x=(1,2,3);size=len(grid)
    a=grid.index((0,1,2,0,0));b=grid.index((0,1,2,0,1));i=grid.index((0,1,2,3,0))
    z=np.full(size,-5.);z[a]=1.;z[b]=1.;z[i]=4.
    saved=z.copy()
    for gap in (0.,np.spacing(1.),1.e-6,1.e-5/2):
        z[b]=1.+gap
        assert D.guarded(x,z,lambda:saved)==((grid[a],6),True)
    z[b]=1.0001
    assert D.guarded(x,z,lambda:None)==((grid[b],0),False)
    z[i]=z[b]
    assert D.guarded(x,z,lambda:None)==((grid[b],0),False)
    try:M.Postings([('one',)],np.ones((1,2)),np.zeros(2))
    except ValueError:pass
    else:raise AssertionError('shared vocabulary is empty')
    return dict(exact_and_small_gaps_fallback=4,outside_gap_direct=1,illegal_tie_skipped=1,empty_refused=1)
ARMS=('indexed_dense','float_postings','compact','shared_float')
def profile(idx,dense):
    counts=np.diff(idx.ptr)
    col=np.repeat(np.arange(len(counts),dtype=np.int64),counts)
    values=idx.root[idx.tf]*idx.idf[col]*idx.inv[idx.rows]
    if dense:
        weights=np.zeros((len(counts),idx.n),dtype=np.float64);weights[col,idx.rows]=values
    else:weights=values
    return idx,weights
def output(model,features):
    idx,weights=model
    cols,a=idx.query(features)
    if not len(cols):return idx.b.copy()
    if weights.ndim==2:
        # A stronger comparator than a full dense matrix-vector scan:
        # contiguous active support columns, zero query terms skipped.
        k=a@weights[cols]
    else:
        start=idx.ptr[cols];length=idx.ptr[cols+1]-start
        pos=length.cumsum()
        gather=np.arange(pos[-1])+np.repeat(start+length-pos,length)
        k=np.bincount(idx.rows[gather],np.repeat(a,length)*weights[gather],minlength=idx.n)
    return (.8*k+.2*k*k)@idx.w+idx.b
def prior(t,z,post,coef):
    feat=K.feat(t);a,b=post
    inp={'endpoint':output(a,feat)[None],'joint':output(b,feat)[None]}
    return z+N.design(t.count('<n>'),inp,0,'candidate')@coef
def shared(ts,models):
    layers=[None]*len(ts);by=defaultdict(list)
    for i,t in enumerate(ts):by[t.count('<n>')].append(i)
    for group in by.values():
        bank=M.grouped([ts[i]for i in group],models)
        for j,v in zip(group,bank):layers[j]=v
    return layers
def reference(view,models):
    # H.heterogeneous 'primary' without computing unused per-seed final
    # scores. No precomputed query or answer values.
    g,p,net=models
    held=C.primary([(t,None,x,None,None)for t,x in view],None,supervised=False)
    parts=[C.scores(m,held)for m in net]
    geometry=P.predict(g['typed'],view,'typed')
    z=[]
    for j,(t,x)in enumerate(view):
        e=P.pair_score(p,t);mean=np.mean([u[j]for u in parts],axis=0)
        z.append(U.standard(geometry[j])+U.standard(e)+U.standard(mean))
    return z
@torch.inference_mode()
def run_batch(batch,state,arms,mode):
    out=[None]*len(batch);indices=[];view=[]
    for i,text in enumerate(batch):
        try:_,(t,x)=U.normalize(text)
        except ValueError:continue
        if not 3<=len(x)<=6:continue
        indices.append(i);view.append((t,x))
    if not view:return out
    language,post,coef=state
    if mode=='compact':scores=M.logits(view,*state)
    else:
        bank=shared([t for t,x in view],language)if mode=='shared_float'else reference(view,language)
        scores=[prior(t,z,arms[mode],coef)for (t,x),z in zip(view,bank,strict=True)]
    for i,(_,x),z in zip(indices,view,scores,strict=True):
        out[i]=U.decode(x,z[None,:])
    return out
def raw_inputs(src,held):
    items={t:(t,p,x,y,h)for t,p,x,y,h in held};raw={}
    for row in B.raw(src,'train'):
        _,r=B.qualify(row)
        if r and r[0]in items and r[0]not in raw:
            assert r==items[r[0]]
            raw[r[0]]=row['question']
    return [raw[t]for t,p,x,y,h in held]
def elapsed(batch,state,arms,mode,bs):
    clear();M.cached.cache_clear()
    start=perf_counter();cpu=process_time();out=[]
    for j in range(0,len(batch),bs):out.extend(run_batch(batch[j:j+bs],state,arms,mode))
    return out,perf_counter()-start,process_time()-cpu
def bench(k,spec,src,d,arr):
    state,held,old=fitted(spec,d,k)
    batch=raw_inputs(src,held)
    if len(batch)!=len(arr):raise ValueError('fold drift')
    expected=[];approved=[]
    for text,(t,p,x,y,h),v in zip(batch,held,arr,strict=True):
        try:_,(masked,ns)=U.normalize(text)
        except ValueError:
            expected.append(None);continue
        assert (masked,ns)==(t,x)
        q=v[-1];expected.append((q,B.runplan(x,q)));approved.append(text)
    indexed=tuple(profile(i,True)for i in state[1]);sparse=tuple(profile(i,False)for i in state[1])
    arms=dict(indexed_dense=indexed,float_postings=sparse,shared_float=sparse)
    items=[]
    for a,(_,dense)in zip(state[1],indexed,strict=True):
        numbers={name:v.nbytes for name,v in a.arrays().items()}
        common=sum(numbers[i]for i in ('w','b','keys','idf'))
        items.append(dict(compact=sum(numbers.values()),float_postings=common+numbers['ptr']+numbers['rows']+a.rows.size*8,
            indexed_dense=common+dense.nbytes))
    for arm in ARMS:elapsed(batch[:5],state,arms,arm,1)
    temp=[];reference_misses=Counter()
    for bs in (1,32):
        for turn in range(4):
            order=[ARMS[(j+turn+k)%len(ARMS)]for j in range(len(ARMS))]
            baseline=None
            for mode in order:
                out,wall,cpu=elapsed(batch,state,arms,mode,bs)
                if baseline is None:baseline=out
                diff=sum(a!=b for a,b in zip(out,baseline))
                missed=sum(a!=b for a,b in zip(out,expected))
                reference_misses[mode]+=missed
                temp.append(dict(size=bs,round=turn,mode=mode,wall=wall,cpu=cpu,
                    changed_vs_first=diff,changed_vs_archived=missed))
    # Invalid syntax and unsupported arity at the actual public entry.
    rejected=['A cat ate 1.5 bits and 3 clips with 7 tags.',
        'A person has -4 cards and 6 packs worth 9.','The box is 3 by 7.',
        'Count 2 balls, 4 bikes, 5 shirts, 6 keys, 8 toys, 9 birds and 12 marks.']
    assert all(M.solve(t,state)is None for t in rejected)
    assert all(M.solve(text,state)==old for text,old in zip(batch,expected))
    return dict(k=k,eligible=len(approved),n=len(batch),arm_diffs=reference_misses,timings=temp,structures=items,
        explicit_invalid=len(rejected))
def profile_all(spec,src,d):
    result=[]
    for k in range(3):
        state,held,(_,old)=fitted(spec,d,k)
        rows=[(tuple(map(int,ref[3:])),)for ref in old]
        del state
        result.append(bench(k,spec,src,d,rows));gc.collect()
    stats={}
    for size in (1,32):
        order={}
        for arm in ARMS:
            obs=[t for f in result for t in f['timings']if t['size']==size and t['mode']==arm]
            totals=[sum(t['wall']for t in obs if t['round']==j)for j in range(4)]
            cpu=[sum(t['cpu']for t in obs if t['round']==j)for j in range(4)]
            order[arm]=dict(total_409=totals,median=median(totals),cpu_median=median(cpu))
        for arm in ARMS:order[arm]['vs_compact']=order[arm]['median']/order['compact']['median']
        stats[size]=order
    return dict(raw=result,summary=stats)
def guarded_latency(spec,src,d):
    timings=[];changed=Counter()
    for k in range(3):
        state,held,(_,old)=fitted(spec,d,k)
        inputs=raw_inputs(src,held);raw_expected=[]
        for text,ref,(_,p,x,y,h)in zip(inputs,old,held,strict=True):
            try:U.normalize(text)
            except ValueError:raw_expected.append(None);continue
            plan=tuple(map(int,ref[3:]));raw_expected.append((plan,B.runplan(x,plan)))
        models={'plain':M.solve,'guarded':D.solve}
        for f in models.values():f(inputs[0],state)
        for turn in range(4):
            for name in (['plain','guarded']if (turn+k)%2==0 else ['guarded','plain']):
                clear();M.cached.cache_clear()
                start=perf_counter()
                result=[models[name](text,state)for text in inputs]
                t=perf_counter()-start
                timings.append(dict(round=turn,name=name,k=k,seconds=t))
                changed[name]+=sum(a!=b for a,b in zip(raw_expected,result,strict=True))
    return dict(changed=changed,seconds={key:[sum(x['seconds']for x in timings if x['name']==key and x['round']==turn)
           for turn in range(4)]for key in models})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--directory',type=Path,required=True);p.add_argument('--train',type=Path,required=True)
    p.add_argument('--mode',choices=['compare','bench','guarded'],required=True)
    args=p.parse_args();H.J.setup()
    spec=begin(args.train,args.directory)
    result={'compare':compare,'bench':profile_all,'guarded':guarded_latency}[args.mode](spec,args.train,args.directory)
    print(json.dumps(result,indent=2,sort_keys=True))

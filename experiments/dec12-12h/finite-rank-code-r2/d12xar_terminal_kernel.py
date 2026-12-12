"""Endpoint transfer pilot using masked natural prompts, fixed controls and
no validation choice of vocabulary size, feature scales or fusion.
"""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
import math,argparse,random,json,datetime
import d12xar_terminal_source as D
import d12xar_context_cv2 as H
J=H.J;W=D.W;U=D.U;B=D.B;C=W.C;P=W.P;torch=W.torch;np=W.np
PIN='0c2887fe6353c83014c4877e358cde4eeb7f99fd8129b7cbc978b7ee0abde9b9'
ARMS=('original','repeat','shuffle','connected','endpoint')
SEEDS=(713,997,1201)
VOTE=.80
REG=.45
def load(folder,name,meta):
    path=folder/(name+'.private.npz')
    assert H.digest(path)==meta[name]['file']
    with np.load(path,allow_pickle=False)as saved:data=dict(saved)
    assert B.fingerprint(H.data_hash(data))==meta[name]['tensor_hash']
    return data
def baseline(folder,k,held):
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
    return z
def feat(t):
    marks=[i for i,w in enumerate(t)if w in ('how','what','which','who','when')]
    last=max((i+1 for i,w in enumerate(t[:-1])if w in ('.','!','?')),default=0)
    start=next((i for i in marks if i>=last),marks[-1]if marks else last)
    left=t[:start];goal=t[start:]
    pool=Counter()
    add=lambda key:pool.update([key])
    for tag,seq in [('all',t),('goal',goal),('tail',t[-12:])]:
        s=tuple(U.canon(w)for w in seq)
        for j,w in enumerate(s):
            add((tag,'uni',w))
            if j:add((tag,'bi',s[j-1],w))
            if 1<j:add((tag,'skip',s[j-2],w))
            if w.isalpha()and len(w)>=4:
                add((tag,'suffix',w[-3:]))
            if tag=='goal'and j<6:add((tag,'at',j,w))
            if tag=='goal'and w in left:add((tag,'match',w))
            if w=='<n>':
                for z in (-2,-1,1,2):
                    if 0<=j+z<len(s):add((tag,'edge',z,s[j+z]))
    return pool
def kernel(train,held):
    # Fold vocabulary and document frequencies include unlabeled X in all
    # arms so only the labeled examples change across conditions.
    features=[feat(t)for t in train+held]
    freq=Counter(q for r in features[:len(train)]for q in r)
    common={a:idx for idx,a in enumerate(sorted(q for q,n in freq.items()if n>=2))}
    a=torch.zeros((len(features),len(common)),dtype=torch.float64)
    ix=[];iy=[];data=[]
    for i,r in enumerate(features):
        for key,n in r.items():
            if key in common:
                weight={'all':.85,'goal':1.25,'tail':.65}[key[0]]
                ix.append(i);iy.append(common[key]);data.append(weight*math.sqrt(n)*math.sqrt(1+math.log((1+len(train))/(1+freq[key]))))
    a[ix,iy]=torch.tensor(data,dtype=a.dtype)
    x=torch.nn.functional.normalize(a);k=x@x.T
    return .8*k+.2*k.square(),len(common)
def conditioning(original,extra,arm,seed):
    m=len(original);y=[v for t,v,d,s in original+extra]
    ids=list(range(m));rng=random.Random(seed+412)
    if arm=='repeat':
        bins=defaultdict(list)
        for i,(t,v,d,s)in enumerate(original):
            bins[v,t.count('<n>')].append(i);bins[v,0].append(i)
        for t,v,d,s in extra:ids.append(rng.choice(bins[v,t.count('<n>')]or bins[v,0]))
    elif arm=='connected':ids.extend(i+m for i,(_,_,_,s)in enumerate(extra)if s=='verified_dag')
    elif arm in ('endpoint','shuffle'):
        ids.extend(range(m,m+len(extra)))
        if arm=='shuffle':
            groups=defaultdict(list)
            for j,(t,v,d,s)in enumerate(extra):groups[d,t.count('<n>'),s].append(m+j)
            for g in groups.values():
                drawn=rng.sample([y[i]for i in g],len(g))
                for i,v in zip(g,drawn):y[i]=v
    else:assert arm=='original'
    z=[y[i]for i in ids]
    if arm in ('repeat','shuffle','endpoint'):assert Counter(z)==Counter(q[1]for q in original+extra)
    return ids,torch.nn.functional.one_hot(torch.tensor(z),4).double()
def solve(K,offset,original,extra,arm,seed):
    ids,target=conditioning(original,extra,arm,seed)
    # Exact collapse of repeated points in kernel ridge.
    unique,ix,n=torch.unique(torch.tensor(ids),return_inverse=True,return_counts=True)
    y=torch.zeros(len(unique),4,dtype=K.dtype);y.index_add_(0,ix,target)
    y/=n[:,None]
    assert torch.allclose(y.sum(1),torch.ones(len(y),dtype=y.dtype))
    center=target.mean(0)
    a=K.index_select(0,unique).index_select(1,unique)
    a.diagonal().add_(REG/n.double())
    w=torch.linalg.solve(a,y-center)
    assert torch.isfinite(w).all()
    pred=K[offset:].index_select(1,unique)@w+center
    return pred.numpy(),dict(w=w.numpy(),ids=unique.numpy(),center=center.numpy())
def summarize(test,z,terminal,payload):
    stats=Counter();out=[]
    for (t,p,x,y,h),v,s in zip(test,z,terminal,strict=True):
        q=int(s.argmax());valid=D.possible(len(x),p);single=len(valid)==1
        stats.update(singletons=single,endpoint=int(q in valid and single),any_endpoint=int(q in valid),
                     source=q==D.LAST[p[4]])
        bump=np.asarray([s[D.LAST[r[4]]]for r in B.lattice(len(x))])
        out.append(v+VOTE*U.standard(bump))
    rows,merged=H.one_score(test,payload,out);stats.update(merged)
    return stats,np.asarray(rows,dtype=np.int32)
def run(train,out):
    J.setup()
    pool,X,hold,meta=D.prepare(train);assert meta['fingerprint']==PIN
    start=H.utc();totals=defaultdict(Counter);folds=[];states={};payload=H.R.setup()
    for k in range(3):
        orig=[r[:4]for r in pool if r[-1]!=k];test=[r for r,j in hold if j==k]
        texts=[a[0]for a in orig+X];held=[a[0]for a in test]
        assert not set(texts)&set(held)
        z=baseline(out.parent,k,test)
        K,n=kernel(texts,held)
        record={'k':k,'vocab':n,'base':H.one_score(test,payload,z)[1]}
        candidate={};packet={}
        for arm in ARMS:
            bank=[]
            for seed in SEEDS if arm in ('repeat','shuffle')else (SEEDS[0],):
                raw,state=solve(K,len(texts),orig,X,arm,seed);bank.append(raw)
                packet.update({f'{arm}_{seed}_{a}':b for a,b in state.items()})
            s=np.mean(bank,0)
            stats,d=summarize(test,z,s,payload);packet[arm+'_output']=s
            totals[arm].update(stats);record[arm]=stats;candidate[arm]=d
        record['deltas']={}
        for arm,v in candidate.items():
            d=candidate['endpoint'][:,0]-v[:,0]
            record['deltas'][arm]=dict(wins=int((d>0).sum()),losses=int((d<0).sum()))
        states[k]=H.write_tensors(out.parent,out.stem+f'-f{k}',packet)
        folds.append(record);P.matrix.cache_clear()
    c=totals['endpoint']
    checks={'absolute_program_gate':c['exact']>=193,'robust':c['stable']>=161}
    for arm in ('original','repeat','shuffle'):
        checks[arm]=(c['endpoint']>=totals[arm]['endpoint']+8 and c['exact']>=totals[arm]['exact']+5 and
           sum(r['endpoint']['endpoint']>r[arm]['endpoint']for r in folds)>=2)
    return dict(route='terminal_kernel_transfer',source_sha=H.digest(Path(__file__)),start=start,end=H.utc(),
        gate=checks,admit=all(checks.values()),fingerprint=PIN,totals=dict(totals),folds=folds,states=states,
        limits='Reused upstream TRAIN only. Frozen old scores; conditional stability only for 390 strict triples. Endpoint counts correct unambiguous terminal coarse operation; 33 ambiguous classes score only under any_endpoint. Three permutations/repeats averaged before decisions. Connected DAG variant exploratory; not a promotion arm. No natural-language proof from last marker.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=1);p.add_argument('--train',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();result=run(a.train,a.out)
    with a.out.open('x')as f:json.dump(result,f,sort_keys=True,indent=2)

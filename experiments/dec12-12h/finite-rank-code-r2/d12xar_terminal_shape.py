"""A new TRAIN-only question after the terminal transfer pilot.
Can a signed three-quantity shape residual, orthogonal in the TRAIN targets
to known compatible terminal operation sets, add robust exact functions?
"""
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import argparse,json,random
import d12xar_terminal_kernel as K
import d12xar_orbit_code as Q
D=K.D;H=K.H;J=H.J;B=K.B;U=K.U;np=K.np;torch=K.torch
ARMS=('base','endpoint','repeat','prior','direct','shuffle','residual')
SHAPES=list(dict.fromkeys(Q.orbit(p)for p in Q.E.plans(3)))
assert len(SHAPES)==20
@lru_cache(None)
def shape(p):
    owner=sorted(p[:3])
    normalized=tuple(owner.index(i)for i in p[:3])+p[3:]
    return SHAPES.index(Q.orbit(normalized))
@lru_cache(None)
def plans(n):
    return np.asarray([shape(p)for p in B.lattice(n)]),np.asarray([D.LAST[p[4]]for p in B.lattice(n)])
def recover(d,k):
    name='d12xar-terminal-kernel'
    p=d/(name+'.json')
    assert H.digest(p)=='622d53f5939aa8652821ede96178701bd1127373cf2e6503e08d8910f58dbbcc'
    ref=json.loads(p.read_bytes());key=name+f'-f{k}'
    return K.load(d,key,{key:ref['states'][str(k)]}),ref['folds'][k]
def conditional(train,test):
    kernel,dim=K.kernel([r[0]for r in train],[r[0]for r in test])
    n=len(train)
    m=kernel[:n,:n].clone();m.diagonal().add_(K.REG)
    z=torch.linalg.solve(m,kernel[:n,n:]).T
    labels=torch.nn.functional.one_hot(torch.tensor([shape(p)for _,p,*_ in train]),20).double()
    groups=defaultdict(list)
    for i,(t,p,x,y,h)in enumerate(train):
        groups[D.possible(len(x),p)].append(i)
    exp=labels.clone();noise=labels.clone()
    permutations=[]
    for seed in K.SEEDS:
        rng=random.Random(seed+51717)
        order=list(range(n))
        for ix in groups.values():
            exp[ix]=labels[ix].mean(0)
            for i,j in zip(ix,rng.sample(ix,len(ix))):order[i]=j
        permutations.append(labels[order])
    residual=labels-exp
    for ix in groups.values():
        assert residual[ix].sum(0).abs().max()<1e-9
        for x in permutations:assert torch.equal(x[ix].sum(0),labels[ix].sum(0))
    noise=torch.stack(permutations).mean(0)-exp
    center=labels.mean(0)
    pred=dict(residual=z@residual,shuffle=z@noise,direct=z@(labels-center),prior=z@(exp-center))
    assert torch.allclose(pred['direct'],pred['prior']+pred['residual'],atol=1e-10)
    return {u:v.numpy()for u,v in pred.items()},dim
def run(src,out):
    J.setup()
    T,A,L=U.read(src);f,g,_=U.groups(T,A)
    payload=H.R.setup();totals=defaultdict(Counter);details=[];pins={}
    masks={};pairs=defaultdict(Counter)
    for k in range(3):
        train=[r for r,j in zip(T,f)if j!=k and r[4]is None]
        test=[r for r,j in zip(T,f)if j==k and r[4]is None]
        baseline=K.baseline(out.parent,k,test)
        old,ref=recover(out.parent,k)
        ctrl,dim=conditional(train,test)
        outputs={arm:[]for arm in ARMS};target=[]
        for i,((t,p,x,y,h),z)in enumerate(zip(test,baseline,strict=True)):
            typ,end=plans(len(x));target.append(shape(p))
            for arm in ARMS:
                if arm=='base':scores=z
                else:
                    s=old[('repeat'if arm=='repeat'else'endpoint')+'_output'][i]
                    scores=z+K.VOTE*U.standard(s[end])
                    if arm in ctrl:scores=scores+K.VOTE*U.standard(ctrl[arm][i,typ])
                outputs[arm].append(scores)
        record={};pred={}
        for arm,scores in outputs.items():
            data,count=H.one_score(test,payload,scores)
            decoded=np.asarray([shape(tuple(q[3:]))for q in data])
            count['shape']=int((decoded==target).sum())
            if arm in ('endpoint','repeat','base'):
                assert all(ref[arm][q]==count[q]for q in ('exact','numeric','stable'))
            record[arm]=count;totals[arm].update(count)
            pred[arm]=np.asarray(data,dtype=np.int32)
        for arm in ARMS:
            delta=pred['residual'][:,0]-pred[arm][:,0]
            pairs[arm].update(wins=int((delta>0).sum()),losses=int((delta<0).sum()))
        details.append(record)
        pins[k]=H.write_tensors(out.parent,out.stem+f'-f{k}',{**ctrl,**{'decision_'+a:b for a,b in pred.items()}})
        K.P.matrix.cache_clear()
    t=totals['residual']
    checks={'absolute':t['exact']>=200 and t['stable']>=167,'shape_gain':t['shape']>=totals['endpoint']['shape']+5}
    for arm in ARMS[:-1]:
        checks[arm]=t['exact']>=totals[arm]['exact']+5 and sum(f['residual']['exact']>f[arm]['exact']for f in details)>=2
    return dict(route='terminal_conditioned_shape',source_sha=H.digest(Path(__file__)),input='622d53f5',armlist=ARMS,
        totals=dict(totals),folds=details,paired_vs_residual=pairs,checks=checks,admit=all(checks.values()),pins=pins,
        limits='Reused grouped TRAIN only. Same old frozen decoder and endpoint streams. New 20-shape ridge trained on physical rows alone; no constants and no new source texts. Residual labels have zero mean in every compatible-terminal set. Direct and prior arms omit global mean. Three matched permutations averaged before normalization. Shape under S3 only is diagnostic; full signed function is the primary score.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,default=1)
    a=p.parse_args();result=run(a.train,a.out)
    with a.out.open('x')as f:json.dump(result,f,sort_keys=True,indent=2)

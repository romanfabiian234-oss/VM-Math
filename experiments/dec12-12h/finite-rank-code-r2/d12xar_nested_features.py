"""Produce split-honest base charts and masked recipe priors for a nested
TRAIN study. Do not read scores against labels or select candidates here.
For outer fold k, the calibrator trains on the two other original folds
with each fold's predictions coming exclusively from the opposite one.
The original masked source-neighbor purge across all TRAIN is unchanged.
"""
from collections import defaultdict,Counter
from pathlib import Path
from hashlib import sha256
import random,argparse,json
import d12xar_terminal_shape as S
K=S.K;D=K.D;H=K.H;J=H.J;B=K.B;U=K.U;P=K.P;np=K.np;torch=K.torch
def recipes(train,test):
    ker,dim=K.kernel([t for t,*_ in train],[t for t,*_ in test])
    y=torch.zeros(len(train),24,dtype=torch.float64);groups=defaultdict(list)
    for j,(t,p,x,v,hidden)in enumerate(train):
        n=len(x);assert hidden is None
        codes={(6*r[3]+r[4])for r in (B.lattice(n)[k]for k in B.eqs(n)[B.ext.key(p)])}
        groups[D.possible(n,p)].append(j)
        y[j,list(codes)]=1/len(codes)
    assert torch.allclose(y.sum(1),torch.ones(len(train),dtype=torch.float64))
    answers={};n=len(train)
    base=ker[:n,:n].clone()
    base.diagonal().add_(K.REG)
    for mode in ('joint','null'):
        labels=y
        if mode=='null':
            order=list(range(n));rng=random.Random(48377)
            for ids in groups.values():
                for i,j in zip(ids,rng.sample(ids,len(ids))):order[i]=j
            labels=y[order]
            assert torch.allclose(labels.sum(0),y.sum(0))
            for ids in groups.values():assert torch.allclose(labels[ids].sum(0),y[ids].sum(0))
        mu=labels.mean(0);w=torch.linalg.solve(base,labels-mu)
        pred=ker[n:,:n]@w+mu
        assert torch.isfinite(pred).all()
        answers.update({mode:pred.numpy(),mode+'_mu':mu.numpy(),mode+'_w':w.numpy()})
    return answers
def compute_endpoint(orig,X,held):
    texts=[a[0]for a in orig+X];held=[a[0]for a in held]
    assert not set(texts)&set(held)
    ker,dim=K.kernel(texts,held);answers={}
    for arm in ('repeat','endpoint','original'):
        bank=[]
        for seed in K.SEEDS if arm=='repeat'else (K.SEEDS[0],):
            z,packed=K.solve(ker,len(texts),orig,X,arm,seed)
            bank.append(z);answers.update({f'e_{arm}_{seed}_{k}':v for k,v in packed.items()})
        answers[arm]=np.mean(bank,axis=0)
    return answers
def source(train):
    T,A,L=U.read(train);f,g,_=U.groups(T,A);pool,X,hold,meta=D.prepare(train)
    assert meta['fingerprint']==K.PIN
    return T,A,L,f,g,pool,X
def split(specs,k,outer):
    T,A,L,f,g,pool,X=specs
    include=lambda j: (j!=k) if outer else (j==k)
    tr=[r for r,j in zip(T,f)if include(j)];aux=[r for r,j in zip(A,g)if include(j)]
    ph=[r for r in tr if r[4]is None]
    orig=[r[:4]for r in pool if include(r[-1])]
    test=[r for r,j in zip(T,f)if not include(j)and r[4]is None]
    labels=[j for r,j in zip(T,f)if not include(j)and r[4]is None]
    assert not {r[0]for r in test}&{r[0]for r in tr+aux+X}
    return tr,ph,aux,orig,test,labels
def run(train,out,pulse):
    J.setup()
    source_start=H.utc();specs=source(train);X=specs[-1]
    fits=[];packs={};inventory=[];path=out.parent
    for outer in (False,True):
        for k in range(3):
            tr,ph,aux,orig,test,labels=split(specs,k,outer)
            name=out.stem+('-outer'if outer else '-inner')+str(k)
            fingerprint=B.fingerprint([tr,aux,orig,[r[0]for r in test],labels])
            state=recipes(ph,test)
            if outer:
                old,ref=S.recover(path,k)
                state.update({a:old[a+'_output']for a in ('original','endpoint','repeat')})
                # Outer base logits recomputed by score worker from frozen
                # original anchor tensors. No new training here.
            else:
                def progress(arm,seed,history):
                    fits.append((k,seed,B.fingerprint(history),H.utc()));pulse(dict(start=source_start,fits=fits,packs=packs))
                base=H.rollout_base(tr,ph,aux,specs[2],progress)
                packs[name+'-base']=H.chart_state(path,name,base)
                stream=H.heterogeneous([(t,x)for t,p,x,y,h in test],*base)
                state['marks']=np.asarray(labels,dtype=np.int64)
                state['cut']=np.cumsum([0]+[len(v)for v in stream['primary']])
                for q,z in stream.items():state['chart_'+q]=np.concatenate(z)
                state.update(compute_endpoint(orig,X,test))
            packs[name]=H.write_tensors(path,name,state)
            inventory.append(dict(outer=outer,fold=k,main=len(ph),all=len(tr),aux=len(aux),held=len(test),by_fold=Counter(labels),pin=fingerprint,clock=H.utc()))
            pulse(dict(start=source_start,fits=fits,packs=packs,progress=inventory))
            P.matrix.cache_clear()
    assert len(fits)==9 and len(packs)==9
    return dict(route='nested_operator_prior_features',source_sha=H.digest(Path(__file__)),inputs=K.PIN,inventory=inventory,
        fit_count=len(fits),fits=fits,packs=packs,start=source_start,end=H.utc(),seeds=K.SEEDS,
        limits='Development TRAIN data. Inner features trained on one source fold and evaluated on the two others; each calibration fits only rows not in the outer held fold. Outer chart trained on two folds. No scores used for new model selection here.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,default=1)
    a=p.parse_args()
    def update(packet):
        p=a.out.with_suffix('.progress.json');tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(packet,sort_keys=True,indent=2));tmp.replace(p)
    ans=run(a.train,a.out,update)
    with a.out.open('x')as f:json.dump(ans,f,sort_keys=True,indent=2)

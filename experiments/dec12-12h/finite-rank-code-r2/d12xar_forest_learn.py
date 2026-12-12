"""From raw controlled text to an observation forest and an exact sum/mean.

Text contains 3 one-number factual sentences and a single zero-number goal.
Mention order is observed; owners, witnesses, relative offsets and directions
are not supplied at prediction. We explicitly enumerate acyclic legal actor
assignments. The learned part is reading, not arithmetic or chart search.
"""
from pathlib import Path
from hashlib import sha256
from collections import Counter
from functools import lru_cache
import json,argparse,random
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
import d12xar_forest_parse as R
G=R.G
KEYS=sorted({G.F.weights(f)for f in G.F.trees()})
K=len(KEYS)
SEEDS=(911,2393,4001)
STEPS=112
PIN='9cc9483f8ae9755f98e920e0a832c5d696fa3fc0a8c072d41b44a0acc346ade1'
@lru_cache(None)
def features(t,style):
    return R.features(t,style)
def vocabulary(raw,style):
    bank=set()
    for t,q,m,x,n in raw:
        for row in (*t,q):bank.update(features(row,style))
    return {k:i for i,k in enumerate(sorted(bank))}
def encode(raw,vocab,style):
    X=np.zeros((len(raw),4,len(vocab)),np.float32);ptr=[];keys=[];nums=[]
    for i,(tokens,q,m,x,n)in enumerate(raw):
        for j,row in enumerate((*tokens,q)):
            for k,v in features(row,style).items():
                if k in vocab:X[i,j,vocab[k]]=v
        paths=R.chart(m)
        if not paths:raise ValueError('no consistent actor assignment')
        ptr.append([[6*a+t for a,t in enumerate(p)]for p,f,c in paths])
        keys.append([KEYS.index(c)for p,f,c in paths]);nums.append(x)
    # Three actors, at most 6 choices in each slot. Padding is not a path.
    M=max(map(len,keys))
    U=torch.tensor([u+[[0,0,0]]*(M-len(u))for u in ptr],dtype=torch.long)
    V=torch.tensor([v+[-1]*(M-len(v))for v in keys],dtype=torch.long)
    return F.normalize(torch.tensor(X),dim=2)*5,U,V
def targets(rows):
    return (torch.tensor([KEYS.index(r['coeff'])for r in rows]),
        torch.tensor([int(r['den']==3)for r in rows]),
        torch.tensor([[R.CHOICE.index(k)for k in r['roles']]for r in rows]))
def parts(z,ptr,keys):
    f=z[:,:3,:6].reshape(len(z),18)
    e=f.gather(1,ptr.reshape(len(z),-1)).reshape(ptr.shape).sum(2)
    return e.masked_fill(keys<0,-float('inf')),z[:,3,6:8]
def predict(z,ptr,keys):
    w,g=parts(z,ptr,keys)
    prob=torch.zeros(len(z),K)
    prob.scatter_add_(1,keys.clamp_min(0),F.softmax(w,1))
    return prob.argmax(1),g.argmax(1)
def net(dim):
    return nn.Sequential(nn.Linear(dim,48),nn.SiLU(),nn.Linear(48,8))
def fit(inputs,y,seed,arm):
    torch.manual_seed(seed)
    X,ptr,keys=inputs
    model=net(X.shape[-1])
    opt=torch.optim.AdamW(model.parameters(),lr=.009,weight_decay=.02)
    rng=random.Random(seed+677);track=[]
    for it in range(STEPS):
        idx=rng.sample(range(len(X)),96)
        z=model(X[idx])
        w,g=parts(z,ptr[idx],keys[idx])
        role=F.cross_entropy(z[:,:3,:6].reshape(-1,6),y[2][idx].reshape(-1))
        post=w.masked_fill(keys[idx]!=y[0][idx,None],-float('inf'))
        whole=(w.logsumexp(1)-post.logsumexp(1)).mean()
        loss=F.cross_entropy(g,y[1][idx])+dict(whole=whole,role=role,joint=whole+role)[arm]
        assert loss.isfinite()
        opt.zero_grad();loss.backward();opt.step();track.append(loss.item())
    return model.eval(),G.F.fingerprint(track)
def nearest(x,y,q):
    # Strong retrieval control: score each possible role, then apply the
    # same full structured decoder, not independent nearest-token votes.
    z=torch.zeros(len(q),4,8)
    for a,b,train,test in [(0,6,x[:,:3].flatten(0,1),q[:,:3].flatten(0,1)),(6,8,x[:,3],q[:,3])]:
        labels=y[2].flatten()if a==0 else y[1]
        scores=[]
        for c in range(b-a):
            v=torch.unique(train[labels==c],dim=0)
            scores.append((test@v.T).max(1).values)
        vals=torch.stack(scores,1)
        if a==0:z[:,:3,:6]=vals.reshape(len(q),3,6)
        else:z[:,3,6:8]=vals
    return z
def metric(pred,rows):
    labels,goals,_=targets(rows)
    p,q=pred
    assert p.shape==q.shape==labels.shape
    ag=p==labels;gg=q==goals;ok=ag&gg
    outcomes=ok.view(-1,4);role=ag.view(-1,4)
    numeric=sum(G.F.query(KEYS[i],(1,3)[j],r['numbers'])==r['y']for i,j,r in zip(p.tolist(),q.tolist(),rows,strict=True))
    return dict(n=len(rows),exact=int(ok.sum()),function_only=int(ag.sum()),goal_only=int(gg.sum()),
        chain=int(outcomes[:,:2].sum()),fork=int(outcomes[:,2:].sum()),numeric=numeric,
        all4=int(outcomes.all(1).sum()),both_links=int((role[:,0]&role[:,2]).sum()),
        decisions=G.F.fingerprint([p.tolist(),q.tolist()]))
def job(folder):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    tr,dev=G.split()
    assert G.F.fingerprint((tr,dev))==PIN
    pack={n:[R.parse(r['text'])for r in group]for n,group in dict(fit=tr,**dev).items()}
    y=targets(tr);reports={};costs=[];archives={}
    for style in ('pos','bag'):
        vocab=vocabulary(pack['fit'],style)
        sets={k:encode(v,vocab,style)for k,v in pack.items()}
        if style=='pos': 
            reports['nearest']={k:metric(predict(nearest(sets['fit'][0],y,x),u,v),dev[k])
                for k,(x,u,v)in sets.items()if k!='fit'}
        for arm in (('whole','role','joint')if style=='pos'else('joint',)):
            name=arm if style=='pos'else 'bag'
            reports[name]=[]
            for seed in SEEDS:
                model,digest=fit(sets['fit'],y,seed,arm)
                result={k:metric(predict(model(x),u,v),dev[k])for k,(x,u,v)in sets.items()if k!='fit'}
                reports[name].append(result)
                costs.append((name,seed,digest))
                if style=='pos':
                    state={k:p.detach().numpy()for k,p in model.state_dict().items()}
                    ar=folder/f'd12xar-forest-{name}-{seed}.private.npz'
                    with ar.open('xb')as f:np.savez(f,**state)
                    archives[ar.name]=sha256(ar.read_bytes()).hexdigest()
    metric_gate=lambda n,j:all(reports['joint'][j][n]['all4']>=other[n]['all4']+3
        for other in (reports['nearest'],reports['whole'][j],reports['role'][j],reports['bag'][j]))
    gate=all(metric_gate(n,j)for n in ('rephrased','shift')for j in range(len(SEEDS)))
    return dict(route='observation_chart_controlled_training',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        seeds=SEEDS,steps=STEPS,inputs=PIN,metrics=reports,costs=costs,archives=archives,admit=gate,
        limits='All tasks are authored developer templates. Primary joint requires ≥+3 full quartets vs each control on both wording changes in all seeds. Flat legal chart plus identical learned role and/or denotation objectives; retrieval has exact training role supervision. No evidence outside tested domain.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True)
    a=p.parse_args();result=job(a.out.parent)
    with a.out.open('x')as f:json.dump(result,f,indent=2,sort_keys=True)


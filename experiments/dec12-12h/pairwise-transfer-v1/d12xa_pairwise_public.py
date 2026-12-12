"""Compact, reproducible pairwise relation transfer diagnostic.

Prerequisites: d12a_broad_package, d12a_role_geometry,
d12a_projection_runtime, d12a_plain_integer and d12a_critic_portable from
the earlier two-step research bundle, with their transitive imports.
TRIAL ONLY: uses no new pretrained weights and does not replace the primary path.
Replays TRAIN-only 3-fold scoring and optional GSM8K TEST from pinned files.
The older geometry baseline and this model both fit only TRAIN; text-level
meaning is not certified by correct arithmetic or by a matched benchmark.
"""
from pathlib import Path
from functools import lru_cache
from itertools import combinations
from collections import Counter
from hashlib import sha256
import argparse,json
import numpy as np
import torch
from torch.nn import functional as F
import d12a_broad_package as B
import d12a_role_geometry as G
from d12a_projection_runtime import decode
from d12a_plain_integer import normalize
from d12a_critic_portable import groups

PIN='f0ea53154fcd5cfb68f3369613d0f186db2227ed2db9c38cc617084543ada046'
TEST='3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'
def derive(n,steps):
    nodes=[(j,) for j in range(n)]
    labels={}
    for a,b,u in steps:
        if set(nodes[a])&set(nodes[b]):return None
        for i in nodes[a]:
            for j in nodes[b]:
                label=u if i<j else {1:4,3:5}.get(u,u)
                labels[tuple(sorted((i,j)))]=(label,int(max(a,b)<n))
        nodes.append(nodes[a]+nodes[b])
    return labels

def read(train):
    primary,_=B.prepare(train)
    examples={};aux=[];seen=set()
    for r in B.raw(train,'train'):
        try:t,ns=B.parse_extended(r['question'])
        except ValueError:continue
        if t in seen or int(sha256(' '.join(t).encode()).hexdigest(),16)%7==0:continue
        steps=B.formulas(r['answer'])
        if not steps or len(steps)>6:continue
        status,nodes=B.graph(ns,steps)
        if not nodes or any(z[0]=='k'for a,op,b in nodes for z in (a,b)):continue
        seen.add(t);n=len(ns)
        def index(a):return a[1]+(n if a[0]=='r' else 0)
        path=[]
        for left,u,right in nodes:
            i,j=index(left),index(right)
            if u in (0,2):i,j=sorted((i,j))
            path.append((i,j,u))
        labels=derive(n,path)
        if not labels:continue
        examples[t]=labels
        if len(path)!=2:aux.append((t,tuple(path),ns,steps[-1][-1]))
    if B.fingerprint([primary,aux])!=PIN or len(examples)!=588:raise ValueError('source or grammar mismatch')
    return primary,aux,examples

@lru_cache(maxsize=2048)
def inputs(t,mode):
    doc,slot,pair=G.lexical(t,mode)
    n=t.count('<n>');m=len(slot)
    return np.array([doc+slot[i]+slot[j]+pair[i*m+j]+pair[j*m+i] for i,j in combinations(range(n),2)],dtype=np.float64)

def fit_pairs(rows,labels,mode):
    xx=[];yy=[];weight=[]
    for t,*_ in rows:
        truth=labels[t];x=inputs(t,mode)
        for k,pair in enumerate(combinations(range(t.count('<n>')),2)):
            if pair not in truth:continue
            xx.append(x[k]);yy.append(truth[pair]);weight.append(3/len(truth))
    x=torch.tensor(np.array(xx));y=torch.tensor(yy);mass=torch.tensor(weight,dtype=x.dtype)
    w=torch.zeros(x.shape[1],8,dtype=x.dtype,requires_grad=True)
    opt=torch.optim.LBFGS([w],max_iter=85,line_search_fn='strong_wolfe')
    def objective():
        opt.zero_grad(set_to_none=True)
        loss=mass@sum(F.cross_entropy(a,b,reduction='none')for a,b in zip((x@w).split((6,2),1),y.T))+3*w.square().sum()
        loss.backward();return loss
    opt.step(objective)
    if not torch.isfinite(w).all():raise ArithmeticError('nonfinite weights')
    return w.detach().numpy()

def train_arms(primary,aux,labels):
    physical=[r for r in primary if r[4]is None]
    return dict(base=G.fit(primary,'bound'),transfer=fit_pairs(physical+aux,labels,'bound'),
                sibling=fit_pairs(physical,labels,'bound'),shuffle=fit_pairs(physical+aux,labels,'shuffle'))

@lru_cache(maxsize=4)
def indices(n):
    pairs={pair:k for k,pair in enumerate(combinations(range(n),2))}
    table=[]
    for i,j,k,u,v in B.lattice(n):
        root=(n,k,v) if v<4 else (k,n,1 if v==4 else 3)
        labels=derive(n,((i,j,u),root))
        table.append([(pairs[pair],op,d)for pair,(op,d) in labels.items()])
    return np.asarray(table).transpose(2,0,1)

def standard(x):
    return (x-x.mean())/max(x.std(),1e-9)

def predict_arms(models,view):
    if not view:return
    for (t,ns),legacy in zip(view,G.predict(models['base'],view,'bound'),strict=True):
        vals=ns if len(ns)>2 else ns+(B.lexical(t),)
        out={}
        for arm,w in models.items():
            joint=legacy
            if arm!='base' and len(ns)>2:
                x=inputs(t,'shuffle' if arm=='shuffle' else 'bound')
                z=x@w
                op=z[:,:6]-np.logaddexp.reduce(z[:,:6],axis=1)[:,None]
                direct=z[:,6:]-np.logaddexp.reduce(z[:,6:],axis=1)[:,None]
                pair,label,flag=indices(len(ns))
                score=(op[pair,label]+direct[pair,flag]).sum(1)
                joint=standard(legacy)+standard(score)
            out[arm]=decode(vals,joint[None,:])
        yield out

def replay(train,test=None):
    if not __debug__:raise RuntimeError('requires active source and consistency checks')
    T,A,L=read(train)
    folds,aux,_=groups(T,A)
    counts=Counter();deltas=[]
    for j in range(3):
        chosen=[r for r,k in zip(T,folds) if k!=j]
        extra=[r for r,k in zip(A,aux) if k!=j]
        held=[r for r,k in zip(T,folds) if k==j and r[4]is None]
        estimates=predict_arms(train_arms(chosen,extra,L),[(r[0],r[2])for r in held])
        parts=Counter()
        for output,(_,gold,_,answer,_) in zip(estimates,held,strict=True):
            for k,(p,y) in output.items():
                exact=B.ext.key(p)==B.ext.key(gold)
                if exact and y!=answer:raise ArithmeticError('incorrect replay')
                parts[k]+=int(exact)
        deltas.append(parts['transfer']-parts['base']);counts.update(parts)
    result=dict(train_only_blocked=dict(physical=409,extra=len(A),exact=counts,deltas=deltas))
    if test is not None:
        buf=Path(test).read_bytes()
        if sha256(buf).hexdigest()!=TEST:raise ValueError('expected pinned GSM8K TEST')
        rows=[json.loads(line) for line in buf.splitlines()]
        inputs=[];ids=[]
        for j,row in enumerate(rows):
            try:clean,pair=normalize(row['question'])
            except ValueError:continue
            inputs.append(pair);ids.append(j)
        estimates=list(predict_arms(train_arms(T,A,L),inputs))
        correct=Counter()
        for j,pred in zip(ids,estimates,strict=True):
            answer=B.final(rows[j]['answer'])
            for k,(p,y) in pred.items():correct[k]+=int(y==answer)
        result['gsm8k_strict']=dict(total=len(rows),attempted=len(ids),correct=correct)
    return result
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',type=Path,required=True);parser.add_argument('--test',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    print(json.dumps(replay(args.train,args.test),indent=2))

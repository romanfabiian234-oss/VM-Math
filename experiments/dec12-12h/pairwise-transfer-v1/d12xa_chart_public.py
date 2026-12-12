"""VM-Math small physical-pair message graph. Frozen scientific replay.
Signed-integer execution. No application default change. The no-GELU arm
still uses LayerNorm. The detached arm stops the chart gradient into pair
logits; pair supervision and shared document inputs remain active. Uses
d12xa_propagation_public and its dependencies. Does not combine the separately
studied virtual-coordinate override. Requires official pinned GSM8K files.
"""
from pathlib import Path
from itertools import combinations
import argparse,json,hashlib
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import d12xa_propagation_public as P
U=P.U
B=U.B
matrix=P.matrix
def incidence(n):
    ip,u,d=U.indices(n);routes=6*np.array([p[3]for p in B.lattice(n)])+np.array([p[4]for p in B.lattice(n)])
    return [torch.as_tensor(a.copy(),dtype=torch.long)for a in (ip,u,d,routes)]
class Messages(nn.Module):
    def __init__(self,widths,arm):
        super().__init__()
        a,b,c=widths
        self.arm=arm
        self.nodes=nn.Linear(b,48)
        self.doc=nn.Linear(a,48)
        self.links=nn.Linear(c,48)
        self.goal=nn.Linear(48,24)
        self.first=nn.Linear(48,48,bias=False)
        self.second=nn.Linear(48,48,bias=False)
        self.norm=nn.LayerNorm(48)
        self.out=nn.Linear(48,8)
        self.dropout=nn.Dropout(.20)
        self.dimension=nn.Linear(32,1,bias=False)
        self.register_buffer('reverse',torch.tensor([0,4,2,5,1,3,6,7]))
    def forward(self,d,x,r,i,j):
        doc=self.doc(d)
        node=self.nodes(x)
        a,b=self.first(node),self.second(node)
        raw=self.links(r)+doc[:,None,:]+a[:,i]+b[:,j]
        h=self.norm(raw)
        if self.arm!='affine':h=F.gelu(h)
        both=self.out(self.dropout(h))
        q,k=both.chunk(2,dim=1)
        z=(q+k[:,:,self.reverse])*.5
        return z,self.goal(self.dropout(doc))
def chart(net,z,g,maps,typed):
    pair,op,d,route=maps
    a,b=z.split((6,2),-1)
    paths=(F.log_softmax(a,-1)[:,pair,op]+F.log_softmax(b,-1)[:,pair,d]).sum(2)
    if net.arm=='detach':paths=paths.detach()
    return paths+g[:,route]+net.dimension(typed).squeeze(-1)
def pack(rows,labels=None,mode='bound'):
    grouped={}
    for idx,r in enumerate(rows):
        n=len(r[2]);assert n>=2 # 2-slot auxiliary uses a padded dummy in geometry but no edge to it.
        grouped.setdefault(n,[]).append((idx,r))
    batch=[]
    for n,samples in grouped.items():
        ids,rs=zip(*samples)
        d,x,e=zip(*(U.cue(r[0],mode)for r in rs))
        pairs=list(combinations(range(n),2))
        i,j=map(lambda v:torch.tensor(v),zip(*pairs))
        ii,jj=torch.cat([i,j]),torch.cat([j,i])
        edge=torch.tensor(e,dtype=torch.float32)[:,ii*max(n,3)+jj]
        tensors=(torch.tensor(d,dtype=torch.float32),torch.tensor(x,dtype=torch.float32),edge,ii,jj)
        y=torch.full((len(samples),len(pairs),2),-100,dtype=torch.long)
        if labels is not None:
            for a,r in enumerate(rs):
                for b,pair in enumerate(pairs):
                    if pair in labels[r[0]]:y[a,b]=torch.tensor(labels[r[0]][pair])
        batch.append((ids,tensors,y))
    return batch
def primary(rows,labels,mode='bound',supervised=True):
    out=[]
    for ids,data,y in pack(rows,labels,mode):
        n=data[1].shape[1];maps=incidence(n)
        q=torch.tensor(np.stack([matrix(rows[i][0],'typed')for i in ids]),dtype=torch.float32)
        target=torch.zeros(len(ids),len(B.lattice(n)),dtype=torch.bool)
        if supervised:
            for k,i in enumerate(ids):
                paths=B.eqs(n)[B.ext.key(rows[i][1])];target[k,paths]=True
        out.append((ids,data,y,maps,q,target))
    return out
def losses(net,main,aux):
    primary_loss=relation=0.
    n=m=0
    def terms(z,y):
        c=torch.stack([F.cross_entropy(p.transpose(1,2),y[:,:,j],ignore_index=-100,reduction='none')
             for j,p in enumerate(z.split((6,2),-1))]).sum(0)
        return (c.sum(1)/y[:,:,0].ne(-100).sum(1).clamp_min(1)).sum()
    for ids,data,y,maps,q,gold in main:
        z,k=net(*data)
        logit=chart(net,z,k,maps,q)
        primary_loss+=(logit.logsumexp(-1)-logit.masked_fill(~gold,-torch.inf).logsumexp(-1)).sum()
        relation+=terms(z,y)
        n+=len(ids)
    for ids,data,y in aux:
        z,k=net(*data)
        relation+=terms(z,y);m+=len(ids)
    return primary_loss/n,relation/(n+m)
def init(pack,arm,seed):
    torch.manual_seed(seed)
    model=Messages([a.shape[-1]for a in pack[0][1][:3]],arm)
    return model
def step(net,opt,main,aux):
    net.train();opt.zero_grad(set_to_none=True)
    a,b=losses(net,main,aux)
    loss=a+.50*b
    loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
    opt.step()
    return float(loss.detach())
SEEDS=(713,997,1201)
STEPS=132
ARMS=('joint','detach','affine')
@torch.inference_mode()
def scores(net,held):
    net.eval();result=[None]*sum(len(z[0])for z in held)
    for ids,data,blank,maps,q,gold in held:
        assert not gold.any()and blank.eq(-100).all()
        z=chart(net,*net(*data),maps,q).double().numpy()
        for i,v in zip(ids,z):result[i]=v
    return result
def fit_one(arm,seed,main,aux):
    model=init(main,arm,seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.02)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=STEPS,eta_min=.0005)
    values=[]
    for k in range(STEPS):
        values.append(step(model,opt,main,aux));schedule.step()
    return model.eval(),values

def train_models(src):
    T,A,L=U.read(src)
    tr=[r for r in T if r[4]is None]
    ref=P.train_models(T,A,L,arms=('typed',))
    m=primary(tr,L);q=pack(A,L)
    return ref,{k:[fit_one(k,seed,m,q)[0]for seed in SEEDS]for k in ARMS}
def forecasts(state,view):
    (w,r,legacy),nets=state
    if not view:return {k:[]for k in ('typed',*ARMS)}
    base=P.predict(w['typed'],view,'typed')
    old=U.predict(legacy,view,'legacy')
    out={k:[None]*len(view)for k in ('typed',*ARMS)}
    ix=[]
    for j,(t,ns)in enumerate(view):
        if len(ns)==2:
            v=U.decode(ns+(B.lexical(t),),old[j][None,:])
            for k in out:out[k][j]=v
        else:ix.append(j)
    for b in range(0,len(ix),48):
        sel=ix[b:b+48];rows=[(view[i][0],None,view[i][1],None,None)for i in sel]
        held=primary(rows,None,supervised=False)
        multi={k:[scores(net,held)for net in models]for k,models in nets.items()}
        for a,j in enumerate(sel):
            t,ns=view[j]
            q=U.standard(base[j])+U.standard(P.pair_score(r,t))
            out['typed'][j]=U.decode(ns,q[None,:])
            for k,vals in multi.items():
                score=q+U.standard(np.mean([v[a]for v in vals],0))
                out[k][j]=U.decode(ns,score[None,:])
    matrix.cache_clear()
    return out
def predict_text(models,text):
    """Original strict unsigned-literal frontend; returns all research arms."""
    try:_,v=U.normalize(text)
    except ValueError:return None
    return {k:z[0]for k,z in forecasts(models,[v]).items()}
def replay(train,test):
    if not __debug__:raise RuntimeError('run with active source checks')
    state=train_models(train)
    raw=test.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=U.TEST:raise ValueError('pinned GSM test required')
    rows=[json.loads(line)for line in raw.splitlines()]
    view=[];ids=[]
    for j,r in enumerate(rows):
        try:_,item=U.normalize(r['question'])
        except ValueError:continue
        view.append(item);ids.append(j)
    pred=forecasts(state,view)
    out={k:sum(y==B.final(rows[j]['answer'])for j,(p,y)in zip(ids,items,strict=True))for k,items in pred.items()}
    size=sum(p.numel()for p in state[1]['detach'][0].parameters())
    return dict(graph_parameters=size,eligible=len(ids),total=len(rows),correct=out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train',type=Path,required=True);p.add_argument('--test',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    print(json.dumps(replay(a.train,a.test),indent=2))

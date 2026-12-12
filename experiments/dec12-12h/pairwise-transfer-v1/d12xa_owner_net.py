"""Restricted 12-class comparison role probe. Not a full language solver.
The learner sees only anonymous graph tensors. Owner positions in the loss
are available on the synthetic training set, never on evaluation inputs.
"""
from torch import nn
import torch
import numpy as np
from torch.nn import functional as F
import d12xa_owner_stories as A
import d12xa_mention_net as G
C=A.C;B=A.B;S=A.S
MODES=('erased','plain','shifted','owner')
SEEDS=(1301,1423,1619)
STEPS=144
def pack(ts,mode):
    if mode not in MODES:raise ValueError('unknown arm')
    x,neigh,slot,j=G.tensor([(t,)for t in ts],'anonymous'if mode=='erased'else'ordered')
    width=max(map(len,ts));pos=torch.arange(1,len(x))
    starts=np.cumsum([1]+[len(t)for t in ts[:-1]])
    ids=torch.zeros(len(ts),width,dtype=torch.long)
    for i,(t,k)in enumerate(zip(ts,starts)):ids[i,:len(t)]=torch.arange(k,k+len(t))
    rel=torch.arange(len(x))[:,None]-slot[j]
    features=torch.cat([rel.sign().float(),(rel.abs()/8).clamp(max=1),rel.eq(0).float()],1)
    v=torch.cat((x,features),1);v[0]=0
    return v,neigh,slot,ids
class Pointer(nn.Module):
    def __init__(self,d,h=28):
        super().__init__()
        self.embed=nn.Linear(d,h)
        self.layer=nn.Linear(h*7,h)
        self.norm=nn.LayerNorm(h)
        self.attention=nn.Linear(h,1)
        self.head=nn.Sequential(nn.Linear(4*h,64),nn.GELU(),nn.Dropout(.12),nn.Linear(64,12))
    def forward(self,x,neigh,slots,ids):
        z=self.embed(x).tanh();active=torch.arange(len(x)).ne(0).float()[:,None]
        for _ in range(3):
            z=z*active
            local=torch.cat((z,z[neigh].flatten(1)),1)
            z=self.norm(z+F.gelu(self.layer(local)))
        z=z*active
        logp=self.attention(z).squeeze(1)[ids].masked_fill(ids==0,-torch.inf).log_softmax(1)
        seq=z[ids]
        read=torch.bmm(logp.exp()[:,None,:],seq).squeeze(1)
        mean=seq.sum(1)/ids.ne(0).sum(1,keepdim=True)
        state=torch.cat((z[slots].flatten(1),mean,read),1)
        return self.head(state),logp
def fit(rows,mode,seed):
    ts=[r['t']for r in rows]
    data=pack(ts,mode)
    y=torch.tensor([r['label']for r in rows])
    where=torch.tensor([[((i+1)%len(r['t'])if mode=='shifted'else i)for i in r['owner']]for r in rows])
    torch.manual_seed(seed)
    net=Pointer(data[0].shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.02)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=STEPS,eta_min=.0004)
    history=[]
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        z,att=net(*data)
        loss=F.cross_entropy(z,y)
        if mode in ('owner','shifted'):loss=loss-.4*att.gather(1,where).mean()
        loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        opt.step();sched.step();history.append(float(loss.detach()))
    return net.eval(),history
@torch.inference_mode()
def raw(net,ts,mode):
    data=pack(ts,mode);z,logp=net(*data)
    return z.softmax(1).numpy(),logp.exp().numpy()
def output(scores,ns):
    allowed=np.array([A.V.evaluate(b,p,*ns)is not None for b,d,u,v,p,c in C.FRAMES])
    return np.where(allowed,scores,-np.inf).argmax().item()
def predict(models,text,mode='owner'):
    try:_,(t,ns)=S.U.normalize(text)
    except ValueError:return None
    if len(ns)!=2:return None
    probs=np.mean([raw(m,[t],mode)[0][0]for m in models],0)
    b,d,u,v,p,cid=C.FRAMES[output(probs,ns)]
    return b,p
def lexical(t):
    positions=[j for j,w in enumerate(t)if w=='<n>']
    markers={'more','fewer','times'}
    r=next((j for j,q in enumerate(positions)if len(t)>q+1 and t[q+1]in markers),None)
    if r is None:return None
    b=1-r;w=t[positions[r]+1]
    kind='difference'if w=='times'and 'difference'in t else 'multiply'if w=='times'else w
    # A transparent comparison: use overlap to the prior subject vs comparative
    # object, with no manually coded special cases for evaluation syntax.
    base=[k for k in range(len(t))if t[k]in ('.','?',',',';','!','while')]
    def span(j):
        x=positions[j]
        l=max([i for i in base if i<x],default=-1)+1
        z=min([i for i in base if i>x],default=len(t))
        return l,x,z
    l,x,z=span(b);terms=lambda words:{v for w in words if (v:=A.M.key(w,'ordered'))}
    known=terms(t[l:z])
    l,x,z=span(r)
    marker=max((i for i in range(x+1,z)if t[i]in ('than','as')),default=z)
    lhs=terms(t[l:x]);rhs=terms(t[marker+1:z])
    inv=len(known&lhs)>len(known&rhs)
    return 6*b+A.role(kind,inv)

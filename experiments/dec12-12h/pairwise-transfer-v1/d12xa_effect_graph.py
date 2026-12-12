"""Detached chart + class-invariant rational role contrast. No numeric inputs,
source traces or occurrence labels enter the effect branch. Soft features only."""
from functools import lru_cache
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import d12xa_chart_public as C
import d12xa_effects as E
P=C.P;U=C.U;B=C.B
ARMS=('detach','aligned','misbound')
@lru_cache(maxsize=5)
def stencil(n):
    table=E.lookup(n)
    order=[(None,p)for p in B.lattice(n)]if n>=3 else [(h,p)for h in E.V.FAMILIES for p in B.lattice(3)]
    nodes,edges=zip(*(table[key]for key in order))
    return tuple(torch.tensor(x,dtype=torch.float32).flatten(1).T.contiguous()for x in (nodes,edges))
def train_views(rows,labels,supervised=True):
    batches=[]
    for ids,data,y,maps,q,target in C.primary(rows,labels,supervised=supervised):
        n=data[1].shape[1]
        wrong=[]
        for i in ids:
            s=1+int(B.fingerprint(rows[i][0]),16)%(n-1)
            wrong.append([(j+s)%n for j in range(n)])
        wrong=torch.tensor(wrong)
        batches.append((ids,data,y,maps,q,target,wrong))
    return batches
class Augmented(C.Messages):
    def __init__(self,widths,mode):
        super().__init__(widths,'detach')
        self.mode=mode
        # Exactly same initialization, stochastic sequence, updates and auxiliary
        # supervision for all variants. Detached control has a disabled branch.
        self.rx=nn.Parameter(torch.zeros(widths[1],17))
        self.rr=nn.Parameter(torch.zeros(widths[2],9))
    def logits(self,data,maps,typed,wrong):
        z,g=self(*data)
        base=C.chart(self,z,g,maps,typed)
        if self.mode=='detach':return z,base
        d,x,r,i,j=data;n=x.shape[1];m=len(d)
        ex=x@self.rx
        er=x.new_zeros(m,n,n,9)
        er[:,i,j]=r@self.rr
        if self.mode=='misbound':
            ids=torch.arange(m)
            ex=ex[ids[:,None],wrong]
            er=er[ids[:,None,None],wrong[:,:,None],wrong[:,None,:]]
        elif self.mode!='aligned':raise ValueError('arm')
        a,b=stencil(n)
        return z,base+.25*(ex.flatten(1)@a + er.flatten(1)@b)
def objective(net,main,aux):
    primary=relation=0.;n=m=0
    def terms(z,y):
        c=torch.stack([F.cross_entropy(p.transpose(1,2),y[:,:,j],ignore_index=-100,reduction='none')
             for j,p in enumerate(z.split((6,2),-1))]).sum(0)
        return (c.sum(1)/y[:,:,0].ne(-100).sum(1).clamp_min(1)).sum()
    for ids,data,y,maps,q,gold,wrong in main:
        z,logit=net.logits(data,maps,q,wrong)
        primary+=(logit.logsumexp(-1)-logit.masked_fill(~gold,-torch.inf).logsumexp(-1)).sum()
        relation+=terms(z,y)
        n+=len(ids)
    for ids,data,y in aux:
        z,k=net(*data)
        relation+=terms(z,y);m+=len(ids)
    return primary/n+.50*relation/(n+m)
def fit(mode,seed,main,aux):
    torch.manual_seed(seed)
    model=Augmented([a.shape[-1]for a in main[0][1][:3]],mode)
    opt=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.02)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=C.STEPS,eta_min=.0005)
    progress=[]
    for k in range(C.STEPS):
        opt.zero_grad(set_to_none=True)
        loss=objective(model,main,aux)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step();schedule.step()
        progress.append(float(loss.detach()))
    return model.eval(),progress
@torch.inference_mode()
def scores(net,held):
    out=[None]*sum(len(z[0])for z in held)
    for ids,data,y,maps,q,gold,wrong in held:
        assert not gold.any()and y.eq(-100).all()
        _,z=net.logits(data,maps,q,wrong)
        for i,v in zip(ids,z.double().numpy()):out[i]=v
    return out

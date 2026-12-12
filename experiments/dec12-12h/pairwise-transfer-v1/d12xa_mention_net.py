"""Open-vocabulary mention graph, anonymous sequence features. No word ID table."""
import d12xa_mentions as M
from d12xa_operation import S,V,B,masks
import torch
from torch import nn
import numpy as np
R=M.R
def tensor(rows,mode):
    graphs=[M.encode(r[0],mode)for r in rows]
    if any(len(g.slots)!=2 for g in graphs):raise ValueError('two slots required')
    # Zero node shared by missing edges. Flatten ragged texts for sparse gather.
    n=1+sum(len(g.vectors)for g in graphs)
    v=np.zeros((n,len(graphs[0].vectors[0])),dtype=np.float32)
    neighbors=np.zeros((n,6),dtype=np.int64);slots=[];assign=np.zeros(n,dtype=np.int64)
    i=1
    for j,g in enumerate(graphs):
        z=i+len(g.vectors);v[i:z]=g.vectors;assign[i:z]=j
        slots.append([p+i for p in g.slots])
        for k in range(i,z):
            neighbors[k]=[p if i<=p<z else 0 for p in [k-1,k+1,k-2,k+2,g.before[k-i]+i,g.after[k-i]+i]]
        i=z
    assert i==n
    return torch.from_numpy(v),torch.from_numpy(neighbors),torch.tensor(slots),torch.from_numpy(assign)
class Net(nn.Module):
    def __init__(self,width,hidden=24):
        super().__init__()
        self.mix=nn.Linear(width,hidden)
        self.update=nn.Linear(hidden*7,hidden)
        self.norm=nn.LayerNorm(hidden)
        self.dropout=nn.Dropout(.15)
        self.point=nn.Linear(hidden*3,17)
        self.full=nn.Linear(hidden*3,24)
        self.register_buffer('effect',R.contrasts().float())
        self.register_buffer('shape',torch.tensor(masks()[1].T,dtype=torch.float32))
        self.register_buffer('prior',S.SUPPORT.flatten().float())
    def latent(self,x,neigh,slots,assign):
        h=self.mix(x).tanh();m=(torch.arange(len(x))!=0).float()[:,None]
        for j in range(2):
            h=h*m
            z=torch.cat((h,h[neigh].flatten(1)),1)
            h=self.norm(h+torch.nn.functional.gelu(self.update(z)))
        pooled=x.new_zeros(len(slots),h.shape[1])
        pooled.index_add_(0,assign[1:],h[1:])
        pooled/=torch.bincount(assign[1:])[:,None]
        return self.dropout(torch.cat((h[slots[:,0]],h[slots[:,1]],pooled),1))
    def forward(self,*x):
        z=self.latent(*x);a,b,c=z.chunk(3,1)
        nodes=torch.cat((self.point(z),self.point(torch.cat((b,a,c),1))),1)
        op,family=self.full(z).split((16,8),1)
        return nodes@self.effect+op@self.shape+family.repeat_interleave(144,1)+self.prior,family
def train(rows,mode,seed,steps=96):
    data=tensor(rows,mode)
    keys=np.array([V.key(r[4],r[1][0])for r in rows])
    good=torch.tensor(keys[:,None]==S.LABELS)
    labels=torch.tensor([V.FAMILIES.index(r[4])for r in rows])
    torch.manual_seed(seed);net=Net(data[0].shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.007,weight_decay=.03)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=.0005)
    history=[]
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        z,f=net(*data)
        score=(z.logsumexp(1)-z.masked_fill(~good,-torch.inf).logsumexp(1)).mean()
        loss=score+.35*torch.nn.functional.cross_entropy(f,labels)
        loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        opt.step();schedule.step();history.append(float(loss.detach()))
    return net.eval(),history

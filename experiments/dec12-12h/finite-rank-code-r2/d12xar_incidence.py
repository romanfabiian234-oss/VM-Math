"""Stock-flow sign model: pure anonymous token frames -> signed roles.

This module never accepts answer keys, role labels, slot magnitudes, metadata
or grammar parses at prediction time. It assumes one already scoped account.
A direct decoder and every ablation get the same absolute direction targets.
"""
from itertools import product
from collections import Counter
import torch
from torch import nn
from torch.nn import functional as F
ALL=tuple(product((1,-1),repeat=3))
ARMS=('bag','raw','direct','joint')
# Coarse verbal priors: endpoint families, motion verb families, and
# relation prepositions. No polarity or answer assigned by these classes.
CUE={'start':'early','started':'early','opening':'early','before':'early','original':'early',
    'closing':'late','after':'late','end':'late','remained':'late','left':'late',
    'gave':'give','give':'give','sent':'give','send':'give',
    'got':'get','get':'get','receive':'get','received':'get',
    'by':'source','from':'source','to':'destination'}
ACTORS=('<account>','<other>')
def features(t,arm):
    if type(t)is not tuple or not all(type(w)is str for w in t):raise TypeError('token tuple required')
    if arm not in ARMS:raise ValueError(arm)
    x=Counter()
    for w in t:x['w:'+w]=1.
    # The anonymous-word bag has the same verbal priors but removes
    # actor/preposition binding. The raw control has identity-bearing
    # bigrams but no hand-grouped verbal priors.
    if arm!='bag':
        for a,b in zip(t,t[1:]):x['pair:'+a+'/'+b]=1.
    if arm!='raw':
        for w in t:
            if w in CUE:x['cue:'+CUE[w]]=2.
    if arm in ('direct','joint'):
        for i,w in enumerate(t):
            if w not in ACTORS:continue
            for j,a in enumerate(t):
                if a not in CUE:continue
                dist=abs(i-j);side='l'if j<i else'r'
                x['arc:'+w+'/'+side+'/'+CUE[a]]=max(0.,1.75-.25*dist)
                if dist==1:x['linked:'+w+'/'+side+'/'+CUE[a]]=2.
    return {k:v for k,v in x.items()if v}
def matrix(tokens,arm,vocab=None):
    if not all(type(row)is tuple and len(row)==4 for row in tokens):raise ValueError('four clauses')
    lookup={t:features(t,arm)for row in tokens for t in row}
    if vocab is None:vocab=tuple(sorted(set().union(*lookup.values())))
    ix={key:i for i,key in enumerate(vocab)}
    cache={t:torch.tensor([v.get(w,0.)for w in vocab])for t,v in lookup.items()}
    return torch.stack([torch.stack([cache[t]for t in row])for row in tokens]),vocab
def latent(x):
    table=x.new_tensor([(*s,-1)for s in ALL])
    a=(x@table.T)*.5
    # Both directions of every gauge orbit, including all-negative
    # output. Excluding wrong query orientation would inflate accuracy.
    return torch.logaddexp(a,-a)
def direct_features(x):
    i,j=torch.triu_indices(4,4,offset=1)
    return torch.cat((x,x[:,i]*x[:,j]),-1)
class Reader(nn.Module):
    def __init__(self,v,arm):
        super().__init__();self.arm=arm
        self.node=nn.Sequential(nn.Linear(v,24),nn.Tanh(),nn.Linear(24,1))
        self.direct=nn.Linear(10,8)if arm=='direct'else None
    def forward(self,x):
        h=self.node(x).squeeze(-1)
        return (latent(h)if self.direct is None else self.direct(direct_features(h))),h
def loss(out,y,d):
    joint,oriented=out
    return F.cross_entropy(joint,y)+F.binary_cross_entropy_with_logits(oriented,(d+1)/2)
def labels(vectors):
    labels=[tuple(-x*t[-1]for x in t[:3])for t in vectors]
    return torch.tensor([ALL.index(s)for s in labels]),torch.tensor(vectors,dtype=torch.float32)
def fit(tokens,gold,arm,seed,steps=160):
    x,v=matrix(tokens,arm)
    y,d=labels(gold)
    generator=torch.Generator().manual_seed(seed+998)
    torch.manual_seed(seed)
    model=Reader(len(v),arm)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.025)
    curve=[]
    for _ in range(steps):
        rows=torch.randint(len(x),(64,),generator=generator)
        optimizer.zero_grad(set_to_none=True)
        objective=loss(model(x[rows]),y[rows],d[rows])
        objective.backward();optimizer.step()
        curve.append(float(objective.detach()))
    return model.eval(),v,curve
@torch.inference_mode()
def predict(model,v,tokens):
    x,_=matrix(tokens,model.arm,v)
    z,h=model(x)
    return z.numpy(),h.numpy()


"""Rank7 binary choice using interpreted symbols. No generator, order or rule imports."""
import math,random,json,hashlib
from pathlib import Path
import torch
from torch import nn
import numpy as np
from d12xar_stack_compile import Compiled
ARMS=('rank','matrix','lexical','op')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def setup():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)

def encode(code,queries,lexical):
    # Only opcode and own computed expression results, or first raw leaves.
    # Payload IDs excluded from this representation.
    items=[]
    for k,x,y,t,f in queries:
        if type(k)is not int or not 0<=k<4 or t==f or any(type(i)is not int or i not in range(7)for i in (t,f)):
            raise ValueError('choice')
        left,right=code.execute(x),code.execute(y)
        items.append((k,x[0],y[0])if lexical else(k,left,right))
    return torch.tensor(items,dtype=torch.long)

class Predicate(nn.Module):
    def __init__(self,arm,seed):
        super().__init__()
        if arm not in ARMS:raise ValueError('arm')
        self.arm=arm
        torch.manual_seed(seed)
        def zeros(*d):return nn.Parameter(torch.zeros(*d,dtype=torch.float64))
        def noise(d):return nn.Parameter(.2*torch.randn(d,dtype=torch.float64))
        if arm=='rank':
            self.ord=noise(7);self.slope=noise(4);self.tie=zeros(4)
        elif arm=='op':self.score=zeros(4)
        else:self.score=zeros(4,7,7)
    def forward(self,x):
        k,a,b=x.unbind(1)
        if self.arm=='rank':return torch.where(a==b,self.tie[k],self.slope[k]*(self.ord[b]-self.ord[a]))
        if self.arm=='op':return self.score[k]
        return self.score[k,a,b]

def schedule(seed):
    rng=random.Random(seed+1919);seq=[]
    for _ in range(48):
        order=list(range(1512));rng.shuffle(order)
        seq.extend(order[j:j+84]for j in range(0,len(order),84))
    return seq

def fit(net,code,train,seq):
    queries,labels=zip(*train)
    x=encode(code,queries,net.arm=='lexical')
    yes=torch.tensor([q[3]for q in queries]);no=torch.tensor([q[4]for q in queries]);target=torch.tensor(labels)
    assert ((yes==target)^(no==target)).all()
    opt=torch.optim.AdamW(net.parameters(),lr=.04,weight_decay=0)
    losses=[]
    for batch in seq:
        ids=torch.tensor(batch);score=net(x[ids])
        # Negative log probability of observed terminal symbol; the two
        # visible distinct payloads make this equivalent to a binary label.
        chosen=torch.where(yes[ids]==target[ids],score,-score)
        loss=nn.functional.softplus(-chosen).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();losses.append(float(loss.detach()))
    return losses

@torch.no_grad()
def logits(net,code,queries):
    z=net(encode(code,queries,net.arm=='lexical')).detach().numpy()
    if not np.isfinite(z).all():raise ValueError('nonfinite')
    return z
def signature(net,code,train):
    z=logits(net,code,[x for x,y in train[:128]])
    return hashlib.sha256(z.tobytes()).hexdigest()
def save(net,p):
    arrays={k:t.detach().numpy()for k,t in net.state_dict().items()}
    if not all(np.isfinite(z).all()for z in arrays.values()):raise ValueError('nonfinite state')
    with p.open('xb')as f:np.savez(f,**arrays)
    return sha(p)
def load(arm,seed,p,digest):
    if sha(p)!=digest:raise ValueError('SHA')
    net=Predicate(arm,seed)
    with np.load(p,allow_pickle=False)as z:net.load_state_dict({k:torch.from_numpy(z[k])for k in z.files},strict=True)
    return net.eval()

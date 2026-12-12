"""Name7 scratch addresses and reduction tables. Equality is a supplied feature.
The primary learns whether and how strongly to trust it, operation selection
among three candidate pairs, and primitive transitions. No embedded raw IDs.
"""
from hashlib import sha256
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d12xar_ssa_data import ARMS,PAIRS,validate,NTRAIN

def pack(rows):
    if not rows:raise ValueError('empty batch')
    a,b=validate(rows[0]);n=len(b);m=len(a)
    base=np.empty((len(rows),m),np.int64)
    opcode=np.empty((len(rows),n),np.int64)
    match=np.zeros((len(rows),n,3,m+n),np.float32)
    for j,word in enumerate(rows):
        init,steps=validate(word)
        if len(init)!=m or len(steps)!=n:raise ValueError('mixed arity')
        positions={}
        for i,(name,value)in enumerate(init):
            positions[name]=i;base[j,i]=value
        for i,(dest,op,q)in enumerate(steps):
            for k,key in enumerate(q):match[j,i,k,positions[key]]=1
            opcode[j,i]=op-7
            positions[dest]=m+i
    return tuple(map(torch.from_numpy,(base,opcode,match)))

class NamedMachine(nn.Module):
    def __init__(self,arm,given=None):
        super().__init__()
        if arm not in ARMS:raise ValueError('unknown arm')
        if (arm in ('granted','role'))!=(given is not None):raise ValueError('grant boundary')
        self.arm=arm
        self.table=nn.Parameter(.05*torch.randn(9,49,7))
        if arm in ('role','granted','cue'):
            if arm=='cue':given=(0,)*9
            if len(given)!=9 or any(type(c)is not int or not 0<=c<3 for c in given):
                raise ValueError('invalid role code')
            self.register_buffer('role_id',torch.tensor(given))
        else:self.role=nn.Parameter(torch.zeros(9,3))
        if arm not in ('lookup','granted'):
            # Equal prior strength for a reading's exact name match or, in
            # the matched comparator, its fixed absolute position marker.
            self.strength=nn.Parameter(torch.ones(()))
            self.pos=nn.Parameter(torch.zeros(3))

    def pack(self,rows):return pack(rows)
    def address(self,eq):
        if self.arm in ('lookup','granted'):return eq
        w=eq.size(2)
        if self.arm=='absolute':eq=torch.eye(3,w).unsqueeze(0).expand(len(eq),-1,-1)
        loc=torch.arange(w).float()/(w-1)
        return (self.strength*eq+self.pos[:,None]*loc).softmax(-1)

    def forward(self,base,opcode,match):
        cells=F.one_hot(base,num_classes=7).float()
        roles=self.role.softmax(1)if hasattr(self,'role')else F.one_hot(self.role_id,3).float()
        transition=self.table.softmax(2)
        for i,op in enumerate(opcode.unbind(1)):
            address=self.address(match[:,i,:,:cells.size(1)])
            slot=torch.bmm(address,cells)
            q=roles[op]
            # Ordered by request index, not storage order. Roles (0,1),(0,2),(1,2).
            left=slot[:,[0,0,1]];right=slot[:,[1,2,2]]
            z=torch.bmm((q.unsqueeze(2)*left).transpose(1,2),right)
            new=torch.bmm(z.reshape(-1,1,49),transition[op])
            cells=torch.cat((cells,new),1)
        return cells[:,-1].clamp_min(1e-30).log()

def model(arm,seed,given=None):
    torch.manual_seed(seed)
    return NamedMachine(arm,given),.1

def schedule(seed):
    rng=random.Random(seed+3079);seq=[]
    for epoch in range(20):
        batches=[]
        for n in (2,3,4):
            ids=list(range(NTRAIN));rng.shuffle(ids)
            batches.extend((n,ids[j:j+112])for j in range(0,NTRAIN,112))
        rng.shuffle(batches);seq.append(batches)
    return seq

def packet(net,training):
    return {n:(net.pack([x for x,y in v]),torch.tensor([y for x,y in v],dtype=torch.long))for n,v in training.items()}

def fit(net,lr,training,seq,progress=None):
    groups=packet(net,training)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=0.)
    losses=[];count=tokens=0
    net.train()
    for epoch,steps in enumerate(seq):
        total=0.;hits=0
        for n,indices in steps:
            ids=torch.tensor(indices,dtype=torch.long)
            inputs,target=groups[n]
            y=target[ids]
            opt.zero_grad(set_to_none=True)
            out=net(*(v.index_select(0,ids)for v in inputs))
            loss=F.nll_loss(out,y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total+=float(loss.detach())*len(y);hits+=int((out.detach().argmax(1)==y).sum())
            count+=1;tokens+=len(y)*(7*n+6)
        losses.append((total/(3*NTRAIN),hits))
        if progress is not None:progress(epoch+1,losses[-1])
    return losses,count,tokens

def digest(tensor):return sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
@torch.no_grad()
def predict(net,rows):
    net.eval();return net(*net.pack(rows))
def signature(net,train):
    return {str(n):digest(predict(net,[x for x,y in group[:16]]))for n,group in train.items()}
def save(net,path):
    arrays={k:v.detach().cpu().contiguous().numpy()for k,v in net.state_dict().items()}
    if not all(np.isfinite(v).all()for v in arrays.values()):raise ValueError('nonfinite parameters')
    with path.open('xb')as f:np.savez(f,**arrays)
    return sha256(path.read_bytes()).hexdigest()
def load(arm,seed,path,expected,given=None):
    if sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('archive SHA')
    net,_=model(arm,seed,given)
    with np.load(path,allow_pickle=False)as d:
        params={k:torch.from_numpy(d[k])for k in d.files}
    net.load_state_dict(params,strict=True);net.eval();return net

"""Mix7: learned finite reduction and pair choice from terminal supervision.
Pair selection is an operator-specific linear policy over relative positions.
Soft states retain position marginals, not a joint posterior over stacks.
"""
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import d12xar_stack_model as Z
from d12xar_mix_data import ARMS

def pack(rows):
    n=len(rows[0])//2;W=n+1
    pushes=np.zeros((len(rows),n+1,W,7),np.float32)
    codes=np.zeros((len(rows),n,2),np.int64)
    for b,x in enumerate(rows):
        if len(x)!=2*n+1 or n<1:raise ValueError('mixed length or missing instruction')
        w=t=0
        for v in x:
            if type(v)is not int or not 0<=v<13:raise ValueError('token')
            if v<7:
                if w>=W:raise ValueError('excess leaves')
                pushes[b,t,w,v]=1;w+=1
            else:
                if w<2 or t>=n:raise ValueError('underflow')
                codes[b,t]=v-7,w;w-=1;t+=1
        if w!=1 or t!=n:raise ValueError('not fully reduced')
    return torch.from_numpy(pushes),torch.from_numpy(codes)

@lru_cache(None)
def layout(W,full):
    C=W*(W-1)//2 if full else 2
    pairs=np.zeros((W+1,C,2),np.int64)
    flags=np.zeros((W+1,C,2),np.float32)
    valid=np.zeros((W+1,C),np.bool_)
    carry=np.zeros((W+1,C,W,W),np.float32)
    append=np.zeros((W+1,W,1),np.float32)
    for w in range(2,W+1):
        options=combinations(range(w),2) if full else ([(w-2,w-1),(0,1)]if w>2 else [(0,1)])
        append[w,w-2,0]=1
        for q,(i,j) in enumerate(options):
            pairs[w,q]=i,j
            flags[w,q]=i+j-(w-1),j-i-1
            valid[w,q]=True
            for pos,src in enumerate(k for k in range(w)if k!=i and k!=j):
                carry[w,q,pos,src]=1
    return tuple(map(torch.from_numpy,(pairs,flags,valid,carry.reshape(W+1,C,-1),append)))

class Machine(nn.Module):
    def __init__(self,arm,given=None):
        super().__init__()
        if arm not in ARMS[:-1]:raise ValueError('arm')
        self.arm=arm
        self.table=nn.Parameter(.05*torch.randn(6,49,7))
        if arm=='relative':self.route=nn.Parameter(torch.zeros(6,2))
        elif arm=='shared':self.route=nn.Parameter(torch.zeros(1,2))
        elif arm=='binary':self.route=nn.Parameter(torch.zeros(6))
        else:
            rules=given if arm=='granted'else('L'if arm=='lifo'else'F')*6
            if len(rules)!=6 or any(r not in ('L','F')for r in rules):raise ValueError('rule')
            self.register_buffer('endpoint',torch.tensor([int(r=='F')for r in rules]))
    def pack(self,rows):return pack(rows)
    def choose(self,op,w,flags,valid):
        if self.arm in ('relative','shared'):
            coeff=self.route[op]if self.arm=='relative'else self.route
            logits=(coeff.unsqueeze(1)*flags[w]).sum(-1)
        elif self.arm=='binary':
            p=self.route[op];logits=torch.stack((p,-p),1)
        else:
            q=self.endpoint[op]*(w>2).long()
            return F.one_hot(q,num_classes=2).float()
        return logits.masked_fill(~valid[w],-torch.inf).softmax(1)
    def forward(self,pushes,codes):
        B,_,W,_=pushes.shape
        all_pairs=self.arm in ('relative','shared')
        pairs,flags,valid,carry,append=layout(W,all_pairs)
        b=torch.arange(B).view(-1,1)
        state=pushes[:,0]
        trans=self.table.softmax(-1)
        for t,event in enumerate(codes.unbind(1)):
            op,w=event.unbind(1)
            weights=self.choose(op,w,flags,valid)
            i,j=pairs[w].unbind(2)
            left=state[b,i];right=state[b,j]
            joint=torch.bmm((left*weights.unsqueeze(-1)).transpose(1,2),right)
            reduced=torch.bmm(joint.reshape(B,1,49),trans[op])
            move=torch.bmm(weights.unsqueeze(1),carry[w]).reshape(B,W,W)
            state=torch.bmm(move,state)+append[w]*reduced+pushes[:,t+1]
        return state[:,0].clamp_min(1e-30).log()

def model(arm,seed,given=None):
    if arm!='granted' and given is not None:raise ValueError('no routing metadata')
    torch.manual_seed(seed)
    if arm=='transformer32':
        net=Z.Attention(32,2,4);net.embed=nn.Embedding(13,32)
        return net,.0015
    return Machine(arm,given),.1

def schedule(seed):
    rng=random.Random(seed+3079);seq=[]
    for epoch in range(24):
        batches=[]
        for n in (2,3,4):
            ids=list(range(3360));rng.shuffle(ids)
            batches.extend((n,ids[j:j+112])for j in range(0,3360,112))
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
            count+=1;tokens+=len(y)*(2*n+1)
        losses.append((total/10080,hits))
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

"""Stack7 models. Only inputs are token IDs, arities and terminal class labels.
The final-only learners receive neither the operation table nor paired-anchor
metadata. Stack/queue routing is given, not learned.
"""
import random,math
from hashlib import sha256
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARMS=('lifo','fifo','transformer8','transformer32','lifo_unpaired')
def addresses(rows,fifo):
    """Compile operand indices without consulting any operation meaning."""
    leaves=[];links=[];n=len(rows[0])//2
    for x in rows:
        if len(x)!=2*n+1 or n<1:raise ValueError('mixed or invalid length')
        stack=[];v=[];q=[]
        for w in x:
            if type(w)is not int or not 0<=w<=9:raise ValueError('token')
            if w<7:stack.append(len(v));v.append(w)
            else:
                if len(stack)<2:raise ValueError('underflow')
                if fifo:i=stack.pop(0);j=stack.pop(0)
                else:j=stack.pop();i=stack.pop()
                stack.append(n+1+len(q));q.append((i,j,w-7))
        if len(v)!=n+1 or len(q)!=n or len(stack)!=1:raise ValueError('not one expression')
        leaves.append(v);links.append(q)
    return torch.tensor(leaves,dtype=torch.long),torch.tensor(links,dtype=torch.long)

class Memory(nn.Module):
    def __init__(self,fifo):
        super().__init__()
        self.fifo=fifo
        self.table=nn.Parameter(.05*torch.randn(3,49,7))
    def pack(self,rows):return addresses(rows,self.fifo)
    def forward(self,leaves,links):
        states=F.one_hot(leaves,num_classes=7).float()
        trans=self.table.softmax(-1);b=torch.arange(len(leaves))
        for ids in links.unbind(1):
            left,right,op=ids.unbind(1)
            p=states[b,left];q=states[b,right]
            joint=(p.unsqueeze(2)*q.unsqueeze(1)).flatten(1)
            new=torch.bmm(joint.unsqueeze(1),trans[op])
            states=torch.cat((states,new),dim=1)
        # Log-probabilities, not logits of the terminal operation alone.
        return states[:,-1].clamp_min(1e-30).log()

class Attention(nn.Module):
    def __init__(self,d,layers,heads):
        super().__init__()
        self.embed=nn.Embedding(10,d)
        self.blocks=nn.ModuleList(nn.TransformerEncoderLayer(d,heads,2*d if d==32 else 32,
            dropout=0.,activation='gelu',batch_first=True,norm_first=True)for _ in range(layers))
        self.norm=nn.LayerNorm(d);self.out=nn.Linear(d,7)
    def pack(self,rows):
        words=torch.tensor(rows,dtype=torch.long)
        d=self.embed.embedding_dim
        phase=torch.arange(words.size(1)).float().unsqueeze(1)*torch.exp(-math.log(10000.)*torch.arange(0,d,2)/d)
        position=torch.stack((phase.sin(),phase.cos()),-1).reshape((words.size(1),d))
        geom=position.unsqueeze(0).expand(len(rows),-1,-1).clone()
        arity=2*(words<7).float()-1
        geom[:,:,0]+=arity;geom[:,:,1]+=.5*arity.cumsum(1)
        return words,geom
    def forward(self,words,geom):
        x=self.embed(words)+geom
        for layer in self.blocks:x=layer(x)
        return self.out(self.norm(x[:,-1])).log_softmax(-1)

def model(arm,seed):
    if arm not in ARMS:raise ValueError('unknown arm')
    torch.manual_seed(seed)
    if arm=='transformer8':return Attention(8,1,2),.003
    if arm=='transformer32':return Attention(32,2,4),.0015
    return Memory(arm=='fifo'),.1

def schedule(seed):
    rng=random.Random(seed+3079);seq=[]
    for epoch in range(24):
        batches=[]
        for n in (2,3,4):
            ids=list(range(2016));rng.shuffle(ids)
            batches.extend((n,ids[j:j+112])for j in range(0,2016,112))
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
        losses.append((total/6048,hits))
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
def load(arm,seed,path,expected):
    if sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('archive SHA')
    net,_=model(arm,seed)
    with np.load(path,allow_pickle=False)as d:
        params={k:torch.from_numpy(d[k])for k in d.files}
    net.load_state_dict(params,strict=True);net.eval();return net

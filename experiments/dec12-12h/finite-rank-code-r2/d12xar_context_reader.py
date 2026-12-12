"""Compact reader for a masked two-action integer language.

Only the token tuple enters features(). Identity of each quantity is
obtained from literal order, not magnitude. The deployed decision at
evaluation uses the existing exact two-hop decoder, never the trace.
"""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
from functools import lru_cache
import random,json,argparse,math
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
import d12xar_context_data as D
B=D.B;U=D.U;W=D.W
PIN='77fafaebf715ccdc76ae3293381d79085469b6a3afe468d99395eb0cfde61286'
SEEDS=(713,997,1201)
ARMS=('repeat','scrambled','misbind','context')
STEPS=192
def setup():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
def source(src):
    d=D.corpus(src);assert d[-1]['fingerprint']==PIN
    return d
def split(dataset,k):
    T,A,L,f,g,X,report=dataset
    train=[r for r,j in zip(T,f)if j!=k];primary=[r for r in train if r[4]is None]
    aux=[r for r,j in zip(A,g)if j!=k]
    first=[(t,p[0],ns,len(p))for t,p,ns,y in aux]
    held=[r for r,j in zip(T,f)if j==k and r[4]is None]
    assert not {r[0]for r in train+aux+X}&{r[0]for r in held}
    return train,primary,aux,first,X,held
def supervision(rows):
    C=len(rows);N=max(len(r[2])for r in rows)
    length=len(B.lattice(N))
    idx=torch.zeros(C,length,2,dtype=torch.long)
    valid=torch.zeros(C,length,dtype=torch.bool);true=torch.zeros_like(valid)
    for i,(_,p,x,y,h)in enumerate(rows):
        assert h is None and B.runplan(x,p)==y
        n=len(x);table=B.table(n);idx[i,:len(table)]=table
        valid[i,:len(table)]=True;true[i,B.eqs(n)[B.ext.key(p)]]=True
    assert (valid|~true).all()and true.any(1).all()
    return idx,valid,true
def encode(texts,vocab):
    # No numeric magnitude, target fields or original question delimiter.
    tokens=B.tensorize([(t,)for t in texts],vocab)
    doc=[];slot=[];link=[];mis=[]
    for t in texts:
        a,b,c=U.cue(t,'bound');m=len(b)
        n=t.count('<n>')
        assert 2<=n<=6 and m==max(3,n)
        b0=np.zeros((6,len(b[0])),np.float32);b0[:m]=b
        c0=np.zeros((6,6,len(c[0])),np.float32);c0[:m,:m]=np.asarray(c).reshape(m,m,-1)
        doc.append(a);slot.append(b0);link.append(c0)
        order=list(range(6));rng=random.Random(int(B.fingerprint(t),16))
        while any(i==order[i]for i in range(n)):order[:n]=rng.sample(range(n),n)
        mis.append(order)
    return (*tokens,torch.tensor(doc,dtype=torch.float32),torch.tensor(np.asarray(slot)),torch.tensor(np.asarray(link)),torch.tensor(mis))
def batch(pack,ids,misbind):
    w,c,q,p,m=B.select(pack[:5],ids)
    d,x,r,j=(v[ids]for v in pack[5:])
    return w,c,q,p.gather(1,j)if misbind else p,m,d,x,r
def shuffle(X,seed):
    # Permute complete feasible actions only within equal arity.
    groups=defaultdict(list)
    for idx,r in enumerate(X):groups[len(r[2])].append(idx)
    rng=random.Random(23117+seed);y=list(X)
    for ix in groups.values():
        for i,j in zip(ix,rng.sample(ix,len(ix))):
            t,p,x,d=X[i];y[i]=(t,X[j][1],x,d)
    assert Counter((len(r[2]),r[1])for r in X)==Counter((len(r[2]),r[1])for r in y)
    return y
def repeats(rows,first,X,seed):
    bank=[(p[0],p[1],p[3])for _,p,*_ in rows]+[p for _,p,*_ in first]
    pools=defaultdict(list)
    for i,(p,r)in enumerate(zip(bank,rows+first)):
        pools[len(r[2]),p[2]].append(i);pools[0,p[2]].append(i)
    rng=random.Random(10339+seed);ids=[];miss=0
    for t,(i,j,u),x,d in X:
        k=pools[len(x),u];miss+=not bool(k)
        ids.append(rng.choice(k or pools[0,u]))
    assert all(bank[i][2]==r[1][2]for i,r in zip(ids,X))
    return ids,miss
class Reader(nn.Module):
    def __init__(self,vocab_size,dims):
        super().__init__();doc,slot,pair=dims
        self.word=nn.Embedding(vocab_size,30,padding_idx=0)
        self.tri=nn.Embedding(1024,16,padding_idx=0)
        self.conv=nn.ModuleList(nn.Conv1d(48,96,3,padding=d,dilation=d)for d in (1,2,4))
        self.norm=nn.ModuleList(nn.LayerNorm(48)for _ in range(3))
        self.query=nn.Linear(96,48)
        self.slot=nn.Sequential(nn.Linear(192+slot+doc,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(.18))
        self.pair=nn.Sequential(nn.Linear(192+pair,64),nn.GELU(),nn.Dropout(.15),nn.Linear(64,4*9))
        self.last=nn.Linear(64,6*9)
        self.bias=nn.Linear(48+doc,24)
        self.drop=nn.Dropout(.14)
        self.register_buffer('sym',torch.tensor([True,False,True,False]).reshape(1,1,1,4,1))
    def forward(self,w,c,q,p,m,d,x,r):
        n,l=w.shape
        mask=w.ne(0)
        z=F.embedding_bag(c.reshape(n*l,8),self.tri.weight,mode='mean',padding_idx=0).reshape(n,l,16)
        num=torch.zeros_like(w).scatter_add_(1,p,m.long()).ne(0)
        h=self.drop(torch.cat((self.word(w),z,q.float().unsqueeze(-1),num.float().unsqueeze(-1)),2))
        for layer,norm in zip(self.conv,self.norm):
            a=F.glu(layer(h.transpose(1,2)),1).transpose(1,2)
            h=norm(h+self.drop(a))*mask.unsqueeze(-1)
        pool=lambda b:(h*b.unsqueeze(-1)).sum(1)/b.sum(1,keepdim=True).clamp_min(1)
        mean=pool(mask);goal=pool(q&mask)
        point=h[torch.arange(n)[:,None],p]
        queries=self.query(torch.cat((point,goal[:,None].expand(-1,6,-1)),2))
        logits=torch.bmm(queries,h.transpose(1,2))/math.sqrt(48)
        attention=torch.bmm(logits.masked_fill(~mask[:,None,:],-torch.inf).softmax(-1),h)
        context=torch.cat((goal,mean,d),-1)
        s=self.slot(torch.cat((x,point,attention,context[:,None].expand(-1,6,-1)),2))
        a=s[:,:,None].expand(-1,-1,6,-1);b=s[:,None].expand(-1,6,-1,-1)
        u=self.pair(torch.cat((a,b,a*b,r),3)).reshape(n,6,6,4,9)
        first=torch.where(self.sym,.5*(u+u.transpose(1,2)),u).reshape(n,144,9)
        return first,self.last(s).reshape(n,36,9),self.bias(torch.cat((goal,d),1))
def match(pred,idx):
    first,end,bias=pred
    a,b=idx.unbind(-1);i=torch.arange(len(first))[:,None]
    x=first[i,a];y=end[i,b]
    return x[:,:,0]+y[:,:,0]+bias[i,(a%4)*6+b%6]+.25*(x[:,:,1:]*y[:,:,1:]).sum(2)
def init(train):
    _,_,_,_,_,d,x,r,_=train['pack']
    return Reader(len(train['v'])+2,(d.shape[-1],x.shape[-1],r.shape[-1]))
def data(rows,first,X):
    allrows=rows+first+X
    v=B.vocab(allrows)
    return dict(primary=rows,aux=first,extra=X,pack=encode([r[0]for r in allrows],v),
                label=supervision(rows),v=v)
def fit(packed,seed,arm,steps=STEPS):
    rows,first,X=packed['primary'],packed['aux'],packed['extra']
    torch.manual_seed(seed);rng=random.Random(59731+seed)
    net=init(packed)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.018)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=.00025)
    lab=packed['label']
    extra=shuffle(X,seed) if arm=='scrambled'else X
    base=[(t,(p[0],p[1],p[3]),x,2)for t,p,x,y,h in rows]
    cue=B.aux_lattice(base+first+extra)
    donor,miss=repeats(rows,first,X,seed)
    firstzero=len(rows);extra0=len(rows)+len(first)
    log=[]
    for it in range(steps):
        ids=rng.sample(range(firstzero),20);common=rng.sample(range(firstzero,extra0),10)
        chosen=rng.sample(range(len(X)),20)
        additions=[donor[i]if arm=='repeat'else extra0+i for i in chosen]
        net.train();opt.zero_grad(set_to_none=True)
        observed=batch(packed['pack'],ids+common+additions,arm=='misbind')
        output=net(*observed)
        maps,valid,truth=(v[ids]for v in lab)
        width=int(valid.sum(1).max())
        scores=match(tuple(v[:20]for v in output),maps[:,:width])
        objective=(scores.masked_fill(~valid[:,:width],-torch.inf).logsumexp(1)
            -scores.masked_fill(~truth[:,:width],-torch.inf).logsumexp(1)).mean()
        old=B.first_loss(output[0][20:30],cue,common)
        new=B.first_loss(output[0][30:],cue,additions)
        loss=objective+.45*old+.65*new
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();scheduler.step();log.append([float(v.detach())for v in (loss,objective,old,new)])
    return net.eval(),log,miss
@torch.inference_mode()
def predict(net,vocab,arm,texts):
    enc=encode(texts,vocab)
    scores=[]
    for start in range(0,len(texts),48):
        ids=list(range(start,min(len(texts),start+48)))
        output=net(*batch(enc,ids,arm=='misbind'))
        for j,i in enumerate(ids):
            maps=B.table(texts[i].count('<n>'))
            scores.append(match(tuple(v[j:j+1]for v in output),maps[None])[0].double().numpy())
    return scores


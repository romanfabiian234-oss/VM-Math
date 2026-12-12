"""Controlled two-stage planner. Only token tensors enter Net.forward."""
import d12xar_instruction_data as D
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import json,itertools,math
DATA='5d17dff0ab76c042875c436c2200818f83d95579102b1172ed1b34a677ab4cb2'
def pin(folder,seed):
    p=folder/'d12xar-instruction-data.json'
    assert D.sha(p)==DATA
    meta=json.loads(p.read_bytes())
    for key,f in [('source_sha',D.__file__),('code',D.C.__file__),('codec',D.F.__file__),('protocol','d12xar_instruction_protocol.md')]:
        assert D.sha(f)==meta[key]
    q=p.with_suffix(f'.{seed}.private.json')
    assert D.sha(q)==meta['seals'][D.SEEDS.index(seed)]
    return json.loads(q.read_bytes())
def setup(t):
    torch.set_num_threads(t);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
def tokenize(ss):
    lookup={x:i for i,x in enumerate(D.vocab())}
    return torch.tensor([[[lookup[w]for w in clause]for clause in D.clauses(s)]for s in ss],dtype=torch.long)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(len(D.vocab()),24)
        self.encoder=nn.GRU(24,40,bidirectional=True,batch_first=True)
        self.head=nn.Linear(80,12)
        # Fixed grammar gather, one six-way score sum per syntactic path.
        G={}
        for p in D.C.P:G.setdefault(D.C.algebra(p),[]).append(p)
        assert len(G)==80
        address=[];offset=[]
        for g in G.values():
            a=[[4*h+i for h,i in enumerate(sum(D.unpack(p),()))]for p in g]
            address.append(a+[a[0]]*(6-len(g)))
            offset.append([-math.log(len(g))]*len(g)+[-torch.inf]*(6-len(g)))
        self.register_buffer('addr',torch.tensor(address),persistent=False)
        self.register_buffer('offset',torch.tensor(offset),persistent=False)
    def forward(self,t):
        assert t.ndim==3 and tuple(t.shape[1:])==(2,8)
        _,h=self.encoder(self.emb(t.reshape(-1,8)))
        z=self.head(torch.cat((h[0],h[1]),dim=1)).reshape(-1,24)
        score=z[:,self.addr].sum(-1)
        return torch.logsumexp(score+self.offset,dim=-1)
def symbols(groups):
    tr,_=D.split()
    assert groups==list(tr)
    return torch.tensor([[D.F.encode(D.C.answer(tr[i][0],x))for x in D.C.POSITIVE]for i in groups])
def likelihood(observed,book,kind):
    # shape observations x probes x candidate classes
    known=kind in('mnar','mask')
    y=observed[:,:,None];x=book.T[None,:,:]
    keep=y>=0
    p=0. if kind=='full'else .4
    censor=torch.full(x.shape,p,dtype=torch.float64)
    if known:censor[x==4]=1.
    mask=torch.where(keep,1.-censor,censor)
    error=(x!=y)&keep
    d=error.sum(1)
    hidden=(~keep).sum(1)
    score=torch.where(d==0,hidden.double()/9.,torch.where(d==1,torch.full_like(d,1/36,dtype=torch.float64),0.))
    joint=mask.prod(1)*(score if kind!='mask'else 1.)
    point=mask*torch.where(~keep,1.,torch.where(error,torch.full_like(mask,1/36),torch.full_like(mask,8/9)))
    return joint,point
def evidence(packet,arm):
    n=len(packet['train'])
    if arm=='clean':return 'ce',torch.eye(n)
    kind=arm.split('_')[0]
    y=torch.tensor([e[kind]for e in packet['evidence']])
    if arm=='mnar_shuffle':y=y.roll(1,dims=0)
    if arm=='mnar_blind':kind='mcar'
    if arm=='mnar_mask':kind='mask'
    joint,point=likelihood(y,symbols(packet['train']),kind)
    assert (joint.sum(1)>0).all()and(point.sum(2)>0).all()
    if arm=='mnar_ce':return 'ce',(joint/joint.sum(1,keepdim=True)).float()
    if arm.endswith('point'):return 'point',point.log().float()
    if arm=='full_group':
        assert torch.equal(joint>0,torch.eye(n,dtype=torch.bool))
    return 'joint',joint.log().float()
def criterion(logits,mode,data):
    lp=logits.log_softmax(-1)
    if mode=='ce':raw=(lp*data).sum(-1)
    elif mode=='point':raw=torch.logsumexp(lp[:,None,:]+data,dim=-1).sum(-1)
    elif mode=='joint':raw=torch.logsumexp(lp+data,dim=-1)
    else:raise ValueError(mode)
    return -raw.mean()/9
def steps(packet):
    return torch.stack([tokenize(l)for l in packet['texts']])
def fit(packet,t,arm,seed):
    torch.manual_seed(seed)
    net=Net()
    prior=net_digest(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.01,foreach=False)
    s=torch.tensor(packet['train'],dtype=torch.long)
    e=evidence(packet,arm)
    losses=[]
    if arm=='mnar_bag':t=t.sort(dim=-1).values
    for u in t:
        opt.zero_grad(set_to_none=True)
        loss=criterion(net(u).index_select(1,s),*e)
        assert torch.isfinite(loss)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();losses.append(loss.item())
    return net.eval(),prior,np.array(losses)
def state(n):
    return {'var_'+k:v.detach().numpy()for k,v in n.state_dict().items()}
def net_digest(n):
    return sha256(b''.join(x.tobytes()for x in state(n).values())).hexdigest()
def restore(path,sha):
    assert D.sha(path)==sha
    z=Net()
    with np.load(path,allow_pickle=False)as f:
        z.load_state_dict({k[4:]:torch.from_numpy(f[k])for k in f.files if k.startswith('var_')},strict=True)
    return z.eval()
@torch.no_grad()
def forecast(n,t,arm):
    if arm=='mnar_bag':t=t.sort(dim=-1).values
    return torch.cat([n(v)for v in t.split(96)]).numpy()


"""Matched goal-conditioned convolutional operator-pair optimization diagnostic."""
import argparse, collections, random
import torch
from torch import nn
from torch.nn import functional as F
from research_gsm_role_margin_v416 import atomic_json,panels
from research_gsm_operator_retrieval_v423 import prompt

DEVICE='cpu'
def make(rows,v):
    def tokens(t): return torch.tensor([v.get(x,1) for x in t],dtype=torch.long)
    xs=[tokens(t[0]) for t in rows]
    qs=[tokens(prompt(t[0],'goal')) for t in rows]
    pad=nn.utils.rnn.pad_sequence
    return pad(xs,batch_first=True),pad(qs,batch_first=True),torch.tensor([t[1][3:] for t in rows])
class Net(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.e=nn.Embedding(n,32,padding_idx=0)
        self.conv=nn.Conv1d(32,48,3,padding=1)
        self.h=nn.Sequential(nn.Linear(192,64),nn.GELU(),nn.Linear(64,16))
    def encode(self,t):
        m=t.ne(0)
        z=F.gelu(self.conv(self.e(t).transpose(1,2)))
        avg=(z*m[:,None]).sum(dim=-1)/m.sum(dim=-1).clamp_min(1)[:,None]
        return torch.cat((z.masked_fill(~m[:,None],-1e4).amax(dim=-1),avg),dim=-1)
    def forward(self,x,q):
        return self.h(torch.cat((self.encode(x),self.encode(q)),dim=-1))

def predict(net,data,arm):
    with torch.inference_mode():
        x,q,y=data;z=net(x,q)
        if arm==0:
            w=z.view(-1,2,4,2).logsumexp(dim=3).argmax(dim=2)
        else:
            a=z.argmax(dim=1)
            w=torch.stack([a//4,a%4],dim=1)
        return w,y

def evaluate(net,data,arm,common):
    w,y=predict(net,data,arm)
    b=w.eq(y)
    c=(y!=common).any(dim=1)
    return dict(n=len(y),exact=int(b.all(dim=1).sum()),nonmajority_correct=int((b.all(dim=1)&c).sum()),nonmajority_n=int(c.sum()),
                first=int(b[:,0].sum()),second=int(b[:,1].sum()))
def fit(train,dev,held,v,seed,steps,common):
    torch.manual_seed(seed)
    nets=[Net(len(v)+2),Net(len(v)+2)]
    nets[1].load_state_dict(nets[0].state_dict())
    opt=[torch.optim.AdamW(n.parameters(),lr=.002,weight_decay=.01) for n in nets]
    rng=random.Random(671+seed)
    best=[None,None]
    for i in range(1,steps+1):
        ix=rng.choices(range(len(train[2])),k=24)
        x,q,y=(z[ix] for z in train)
        for a,(n,o) in enumerate(zip(nets,opt)):
            o.zero_grad(set_to_none=True)
            z=n(x,q)
            if a==0:
                z=z.view(-1,2,4,2).logsumexp(dim=3)
                loss=F.cross_entropy(z.flatten(0,1),y.flatten())
            else:
                loss=F.cross_entropy(z,4*y[:,0]+y[:,1])
            loss.backward();nn.utils.clip_grad_norm_(n.parameters(),1.);o.step()
            if i%75==0 or i==steps:
                r=evaluate(n,dev,a,common); key=(r['exact'],r['nonmajority_correct'],-i)
                if best[a] is None or key>best[a][0]:
                    best[a]=(key,r,i,{k:v.detach().clone() for k,v in n.state_dict().items()})
    rows=[]
    for a,n in enumerate(nets):
        _,dev_r,i,state=best[a]
        n.load_state_dict(state)
        rows.append(dict(arm='independent' if a==0 else 'joint',dev_step=i,dev=dev_r,diagnostic=evaluate(n,held,a,common)))
    return rows
def main():
    p=argparse.ArgumentParser()
    for k in ('train','test','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--threads',type=int,required=True)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    (T,D,H),v=panels(a.train,a.test)
    train,dev,held=(make(r,v) for r in (T,D,H))
    common=torch.tensor(collections.Counter(tuple(t[1][3:]) for t in T).most_common(1)[0][0])
    rows=[dict(seed=s,arms=fit(train,dev,held,v,s,900,common)) for s in (37,83)]
    atomic_json(a.out,dict(route='matched_fit',params=sum(p.numel() for p in Net(len(v)+2).parameters()),
        fit=len(T),development=len(D),diagnostic=len(H),steps=900,rows=rows))
if __name__=='__main__': main()

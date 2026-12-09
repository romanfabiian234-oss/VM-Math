"""Capacity-matched source-conditioned neural target selection, conditional on known cue."""
import argparse, random
from hashlib import sha256
from pathlib import Path
from audit_cd_negated_event_v231 import build
from experiment_queue import atomic,read
def fit(a,groups):
 import torch
 from torch import nn
 from torch.nn import functional as F
 torch.manual_seed(a.seed);torch.set_num_threads(1);rng=random.Random(a.seed)
 tr=groups['training-09032012']
 v={w:i+3 for i,w in enumerate(sorted({x for tok,*_ in tr for x in tok}))}
 def batch(rows):
    l=[len(t) for t,*_ in rows];n=max(l)
    x=torch.tensor([[2 if i==c else v.get(w,1) for i,w in enumerate(t)]+[0]*(n-len(t)) for t,c,*_ in rows])
    k=torch.tensor([r[1] for r in rows]);y=torch.tensor([r[3] for r in rows])
    mask=torch.zeros_like(x,dtype=torch.bool)
    for i,r in enumerate(rows):mask[i,r[2]]=True
    return x,torch.tensor(l),k,mask,y
 class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.e=nn.Embedding(len(v)+3,24,padding_idx=0)
        self.w=nn.GRU(24,24,bidirectional=True,batch_first=True)
        self.h=nn.Sequential(nn.Linear(144,32),nn.GELU(),nn.Linear(32,1))
    def forward(self,x,l,k,m):
        z=nn.utils.rnn.pad_packed_sequence(self.w(nn.utils.rnn.pack_padded_sequence(self.e(x),l,batch_first=True,enforce_sorted=False))[0],batch_first=True)[0]
        base=z[torch.arange(len(z)),k] if a.arm=='cue' else z.sum(1)/l[:,None]
        zc=base[:,None,:].expand_as(z)
        return self.h(torch.cat([z,zc,z*zc],dim=-1)).squeeze(-1).masked_fill(~m,-1e5)
 net=Net()
 init=sha256(b''.join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest()
 opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
 for step in range(220):
    *x,y=batch(rng.sample(tr,20));opt.zero_grad(set_to_none=True)
    F.cross_entropy(net(*x),y).backward();opt.step()
 net.eval()
 stats={}
 with torch.inference_mode():
    for name,rows in groups.items():
        if not name.startswith('test'):continue
        yes=[];nearest=[]
        for j in range(0,len(rows),24):
            block=rows[j:j+24];*x,y=batch(block)
            yes.extend((net(*x).argmax(1)==y).tolist())
            nearest.extend(r[3]==min(r[2],key=lambda i:(abs(i-r[1]),i)) for r in block)
        stats[name]=dict(total=len(rows),exact=sum(yes),nearest=sum(nearest),
          harmed=sum(h and not n for h,n in zip(nearest,yes)),rescued=sum(n and not h for h,n in zip(nearest,yes)))
 path=a.out.with_suffix('.pt');tmp=path.with_suffix('.tmp')
 torch.save(dict(state=net.state_dict(),vocab=v,seed=a.seed,arm=a.arm),tmp);tmp.replace(path)
 return dict(stats=stats,parameters=sum(p.numel() for p in net.parameters()),initialization_sha256=init,
     weight_sha256=sha256(path.read_bytes()).hexdigest(),updates=220,seed=a.seed,arm=a.arm)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('root','out','scope'):p.add_argument('--'+k,required=True,type=Path)
 p.add_argument('--seed',required=True,type=int,choices=(73,97));p.add_argument('--arm',required=True,choices=('cue','pool'))
 p.add_argument('--threads',required=True,choices=(1,),type=int)
 a=p.parse_args();s,g=build(a.root)
 assert s['admitted'] and s==read(a.scope)
 atomic(a.out,dict(seals={k:v['seal'] for k,v in s['splits'].items()},**fit(a,g)))

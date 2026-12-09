"""From-scratch order-preserving versus bag-matched query-conditioned passage readout."""
import argparse,random
from hashlib import sha256
from pathlib import Path
from collections import Counter
from audit_condaqa_reversal_v235 import scope,tokens
from experiment_queue import atomic,read
def fit(a, groups):
 import torch
 from torch import nn
 from torch.nn import functional as F
 torch.set_num_threads(1);torch.manual_seed(a.seed);rg=random.Random(a.seed)
 sample={s:[([tokens(x) for x in p],tokens(q),labels) for _,_,q,p,labels in gs] for s,gs in groups.items() if s!='dev'}
 c=Counter(w for p,q,_ in sample['train'] for w in q+[w for t in p for w in t])
 vocab={w:i+2 for i,w in enumerate(sorted(x for x,n in c.items() if n>=3))}
 def batch(groups):
    qs=[q for p,q,y in groups for t in p];ts=[t for p,q,y in groups for t in p]
    if a.arm=='bag':ts=[sorted(t) for t in ts]
    def pack(rows):
        n=max(map(len,rows))
        return torch.tensor([[vocab.get(w,1) for w in row]+[0]*(n-len(row)) for row in rows])
    return pack(ts),pack(qs),torch.tensor([v for p,q,y in groups for v in y])
 class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.e=nn.Embedding(len(vocab)+2,32,padding_idx=0)
        self.ctx=nn.Conv1d(32,32,5,padding=2)
        self.query=nn.Linear(32,32)
        self.head=nn.Sequential(nn.Linear(96,32),nn.GELU(),nn.Linear(32,3))
    def forward(self,p,q):
        emb=self.e(p)
        z=torch.tanh(self.ctx(emb.transpose(1,2)).transpose(1,2)+emb)
        query=self.query(self.e(q).sum(1)/(q!=0).sum(1,keepdim=True))
        s=(z*query[:,None,:]).sum(-1)/32**.5
        weight=torch.softmax(s.masked_fill(p==0,-1e5),1)
        y=(z*weight[:,:,None]).sum(1)
        return self.head(torch.cat([y,query,y*query],-1))
 net=Net();init=sha256(b''.join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest()
 opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
 for _ in range(420):
    p,q,y=batch(rg.sample(sample['train'],8));opt.zero_grad(set_to_none=True)
    F.cross_entropy(net(p,q),y).backward();opt.step()
 net.eval();c=Counter()
 with torch.inference_mode():
    held=sample['test']
    for k in range(0,len(held),16):
        rows=held[k:k+16];p,q,y=batch(rows)
        yh=net(p,q).argmax(1).reshape(-1,4).tolist()
        for guess,(pp,qq,gold) in zip(yh,rows):
            pol=int(gold[0]);yes=[u==v for u,v in zip(guess,gold)]
            c['scope_pair']+=yes[0] and yes[2];c['all_four']+=all(yes)
            c[f'scope_pair_original_{pol}']+=yes[0] and yes[2];c[f'original_{pol}']+=1
            c['total']+=1;c['answer_correct']+=sum(yes)
            c['number_pair']+=(yes[0] and yes[2] and any(v.isdecimal() for v in qq))
            c['predicted_flips']+=guess[0]!=guess[2]
 path=a.out.with_suffix('.pt');tmp=path.with_suffix('.tmp')
 torch.save(dict(model=net.state_dict(),vocab=vocab,arm=a.arm,seed=a.seed),tmp);tmp.replace(path)
 return dict(test=dict(c),initialization_sha256=init,weight_sha256=sha256(path.read_bytes()).hexdigest(),
             arm=a.arm,seed=a.seed,updates=420,parameters=sum(x.numel() for x in net.parameters()))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('root','out','scope'):p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--threads',type=int,choices=[1],required=True);p.add_argument('--seed',type=int,choices=[53,97],required=True)
 p.add_argument('--arm',choices=['ordered','bag'],required=True)
 a=p.parse_args();s,g=scope(a.root);assert s['admitted'] and s==read(a.scope)
 atomic(a.out,dict(seals={k:v['seal'] for k,v in s['summary'].items()},**fit(a,g)))

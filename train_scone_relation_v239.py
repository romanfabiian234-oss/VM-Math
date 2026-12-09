"""Two matched scratch arms; only TRAIN sees paired label-consistency loss."""
import argparse,random,re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from audit_scone_official_six_v238 import build,CATS
from experiment_queue import atomic,read
def tokenize(s):
 return re.findall(r"[a-z]+(?:['’][a-z]+)?|\d+|[^\w\s]",s)
def fit(a,g):
 import torch
 from torch import nn
 from torch.nn import functional as F
 torch.set_num_threads(1);torch.manual_seed(a.seed);rng=random.Random(a.seed)
 rows={k:[([(tokenize(p),tokenize(q)) for p,q in xx],y,seen) for _lex,xx,y,seen in gs] for k,gs in g.items()}
 cv=Counter(w for pg,_,_ in rows['train'] for pair in pg for x in pair for w in x)
 v={w:i+2 for i,w in enumerate(sorted(x for x,n in cv.items() if n>=2))}
 def batch(groups):
    seq=[x for pg,_,_ in groups for x in pg]
    def stack(seq):
        n=max(map(len,seq))
        return torch.tensor([[v.get(w,1) for w in z]+[0]*(n-len(z)) for z in seq])
    return stack([p for p,q in seq]),stack([q for p,q in seq]),torch.tensor([y for _,y,_ in groups]).float()
 class N(nn.Module):
    def __init__(self):
        super().__init__()
        self.e=nn.Embedding(len(v)+2,32,padding_idx=0)
        self.c=nn.Conv1d(32,32,5,padding=2)
        self.h=nn.Sequential(nn.Linear(32*6,48),nn.GELU(),nn.Linear(48,1))
    def enc(self,x):
        e=self.e(x);return torch.tanh(self.c(e.transpose(1,2)).transpose(1,2)+e)
    def forward(self,x,y):
        p,q=self.enc(x),self.enc(y)
        pm=(x!=0);qm=(y!=0)
        s=p@q.transpose(1,2)/(32**.5)
        mp=torch.softmax(s.masked_fill(~qm[:,None,:],-1e5),-1)@q
        mq=torch.softmax(s.transpose(1,2).masked_fill(~pm[:,None,:],-1e5),-1)@p
        def pool(z,m):
            return (z*m.unsqueeze(-1)).sum(1)/m.sum(1,keepdim=True)
        cp,cq=pool(p,pm),pool(q,qm)
        return self.h(torch.cat([cp,cq,cp*cq,pool((p-mp).abs(),pm),pool((q-mq).abs(),qm),pool(q*mq,qm)],dim=-1)).squeeze(-1)
 model=N(); opt=torch.optim.AdamW(model.parameters(),lr=.002)
 init=sha256(b''.join(w.detach().numpy().tobytes() for w in model.parameters())).hexdigest()
 signs=torch.tensor([1.,1.,1.,-1.,-1.])
 for _ in range(600):
    p,q,y=batch(rng.sample(rows['train'],8))
    opt.zero_grad(set_to_none=True)
    z=model(p,q).reshape_as(y); loss=F.binary_cross_entropy_with_logits(z,y)
    if a.arm=='relation':
        loss=loss+.18*F.smooth_l1_loss(z[:,1:],z[:,:1]*signs)
    loss.backward();opt.step()
 model.eval();c=Counter()
 with torch.inference_mode():
    test=rows['test']
    for k in range(0,len(test),20):
        block=test[k:k+20];p,q,y=batch(block)
        preds=(model(p,q).reshape_as(y)>=0).tolist()
        for a0,(_in,b,s) in zip(preds,block):
            ok=[u==v for u,v in zip(a0,b)]
            c['total']+=1;c['all6']+=all(ok);c['unseen_all6']+=all(ok) and not s
            c['surface_invariant']+=a0[0]==a0[1]==a0[2]
            c['scope_flip']+=a0[0]!=a0[4];c['cancel_matches']+=a0[0]==a0[3]
            c['constant_output']+=len(set(a0))==1
            for name,x in zip(CATS,ok):c['correct_'+name]+=x
 path=a.out.with_suffix('.pt');tmp=path.with_suffix('.tmp')
 torch.save(dict(state=model.state_dict(),vocabulary=v,arm=a.arm,seed=a.seed),tmp);tmp.replace(path)
 return dict(metrics=dict(c),parameters=sum(x.numel() for x in model.parameters()),initialization_sha256=init,
   weight_sha256=sha256(path.read_bytes()).hexdigest(),seed=a.seed,arm=a.arm,updates=600)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('root','out','scope'):p.add_argument('--'+k,required=True,type=Path)
 p.add_argument('--threads',required=True,type=int,choices=[1]);p.add_argument('--seed',required=True,type=int,choices=[43,79])
 p.add_argument('--arm',required=True,choices=['independent','relation'])
 a=p.parse_args();s,g=build(a.root)
 assert s['admitted'] and s==read(a.scope)
 atomic(a.out,dict(seals={k:v['seal'] for k,v in s['splits'].items()},**fit(a,g)))

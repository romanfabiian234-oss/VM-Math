"""Small scratch language selector, trained solely on fresh controlled text."""
import argparse,random
from hashlib import sha256
from pathlib import Path
from collections import Counter
from audit_equate_integral_arithmetic_v251 import build,deriv,parse
from experiment_queue import atomic,read
T=[
 ['{a} had {x} {thing}, then {b} gave {a} {y} more {thing}.','{a} found {x} {thing} and later received {y} {thing}.','there were {x} {thing} in the bag and {y} more {thing} outside.','{x} {thing} were packed in the morning and another {y} {thing} were packed later.','{a} collected {x} {thing} first and picked up {y} {thing} later.','{b} gave {x} {thing} to {a}; {a} already had {y} {thing}.'],
 ['{a} had {x} {thing} and gave {y} of the {thing} away.','from her {x} {thing}, {a} lost {y} {thing}.','{a} counted {x} {thing} and then removed {y} {thing}.','{a} baked {x} {thing} and sold {y} of the {thing}.','there were {x} {thing} before {y} {thing} were taken.','{a} started with {x} {thing}; afterward {b} took {y} {thing}.'],
 ['{a} gave away {x} {thing} from the {y} {thing} they had.','after {a} lost {x} {thing}, they recalled they had started with {y} {thing}.','{a} removed {x} {thing}; there were {y} {thing} before that.','{x} {thing} were sold, and the starting total had been {y} {thing}.','{x} {thing} were taken from the original {y} {thing}.','{a} gave {x} {thing} to {b}. before that {a} held {y} {thing}.']]
def synth():
 r=random.Random(142235)
 people=('maya','nora','leo','iris','amira','sven','oliver','dora','mia','sam','tina','bob')
 things=('crates','cakes','pencils','beads','apples','coins','sheets','markers','stickers','tickets','oranges','stones')
 rows=[]
 for lab,templates in enumerate(T):
    for _ in range(360):
        a,b=r.sample(people,2);x,y=r.sample(range(3,83),2)
        if lab==1:x,y=max(x,y),min(x,y)
        if lab==2:x,y=min(x,y),max(x,y)
        s=r.choice(templates).format(a=a,b=b,x=x,y=y,thing=r.choice(things))
        text,n= parse(s)
        rows.append((text,lab))
 return rows
def fit(cfg,held):
 import torch
 from torch import nn
 from torch.nn import functional as F
 torch.manual_seed(cfg.seed);torch.set_num_threads(1);rng=random.Random(cfg.seed)
 tr=synth();v={w:i+2 for i,w in enumerate(sorted({x for t,_ in tr for x in t.split()}))}
 def batch(texts):
    t=[t.split() for t in texts];n=max(len(x) for x in t)
    if cfg.arm=='sorted':t=[sorted(x) for x in t]
    return torch.tensor([[v.get(w,1) for w in x]+[0]*(n-len(x)) for x in t])
 class N(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(len(v)+2,24,padding_idx=0)
        self.c=nn.Conv1d(24,32,5,padding=2)
        self.h=nn.Sequential(nn.Linear(64,32),nn.GELU(),nn.Linear(32,3))
    def forward(self,x):
        t=F.gelu(self.c(self.emb(x).transpose(1,2))).transpose(1,2);m=(x!=0)[:,:,None]
        return self.h(torch.cat([(t*m).sum(1)/m.sum(1),t.masked_fill(~m,-1e4).max(1).values],1))
 net=N();init=sha256(b''.join(x.detach().numpy().tobytes() for x in net.parameters())).hexdigest()
 opt=torch.optim.AdamW(net.parameters(),lr=.003)
 for _ in range(300):
    rr=rng.sample(tr,32)
    opt.zero_grad(set_to_none=True)
    F.cross_entropy(net(batch([t for t,y in rr])),torch.tensor([y for t,y in rr])).backward();opt.step()
 net.eval()
 c=Counter()
 def cue(s):
    t=set(s.split())
    if t&{'left','removed','spent','ate','lost','sold','fewer','less'}:return 1
    return 0
 with torch.inference_mode():
    for i in range(0,len(held),20):
        rr=held[i:i+20];pred=net(batch([t for t,*_ in rr])).argmax(-1).tolist()
        for p,(t,n,op,yes,no) in zip(pred,rr):
            c[f'operation_{op}_total']+=1
            c[f'operation_{op}_correct']+=p==op
            c['correct_pair']+=deriv(*n)[p]==yes and deriv(*n)[p]!=no
            c['always_add']+=op==0;c['lexical_baseline']+=cue(t)==op
            c['token_in_scope']+=sum(w in v for w in t.split());c['token_total']+=len(t.split())
 path=cfg.out.with_suffix('.pt');tmp=path.with_suffix('.tmp')
 torch.save(dict(model=net.state_dict(),vocab=v,seed=cfg.seed,arm=cfg.arm),tmp);tmp.replace(path)
 return dict(metrics=dict(c),weight_sha=sha256(path.read_bytes()).hexdigest(),initialization_sha=init,seed=cfg.seed,arm=cfg.arm,training_rows=len(tr))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('root','overlap','scope','out'):p.add_argument('--'+k,required=True,type=Path)
 p.add_argument('--threads',required=True,type=int,choices=[1]);p.add_argument('--arm',required=True,choices=['ordered','sorted']);p.add_argument('--seed',required=True,type=int,choices=[57,89])
 a=p.parse_args();s,g=build(a.root,a.overlap);assert s['admitted'] and s==read(a.scope)
 atomic(a.out,dict(held_seal=s['seal'],**fit(a,g)))

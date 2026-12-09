"""Scratch five-role stock contribution vs matched answer-only supervision."""
import argparse,json,re,random
from collections import Counter
from hashlib import sha256
from pathlib import Path
from experiment_queue import atomic
T=[
 ('the dispatch record confirmed depot {d} {v} {n} items .','depot {d} did not {base} {n} items .','the dispatcher could not confirm whether depot {d} {v} {n} items .'),
 ('depot {d} {v} {n} items as scheduled .','the note denies that depot {d} {v} {n} items .','the note leaves open whether depot {d} {v} {n} items .'),
 ('yes , depot {d} {v} {n} items .','no , depot {d} did not {base} {n} items .','whether depot {d} {v} {n} items remains disputed .')]
H=[
 ('the movement of {n} items was verified : depot {d} {v} them .','the entry that depot {d} {v} {n} items proved false .','it was unclear whether the entry saying depot {d} {v} {n} items was accurate .'),
 ('for depot {d} , its record says it {v} exactly {n} items .','it is false that {n} items were involved in a movement where depot {d} {v} them .','regarding depot {d} , there is no decision whether it {v} {n} items .'),
 ('the supervisor verified it : depot {d} {v} {n} items .','depot {d} was said to have {v} {n} items , but that never happened .','the ledger shows uncertainty about depot {d} having {v} {n} items .')]
def make(split):
 train=split=='train';rng=random.Random({'train':99151,'familiar':80812,'new':161199}[split]);pool=T if split!='new' else H
 ids=('alpha','beta','gamma','delta') if train else ('epsilon','zeta','iota','kappa')
 groups=[]
 for j in range(480 if train else 90):
    dep=list(rng.sample(ids,2)); nums=rng.sample(list(range(3,92,2)) if train else list(range(2,92,2)),3)
    things=[(dep[0],rng.randrange(2),nums[0],None),(dep[0],rng.randrange(2),nums[1],rng.randrange(2)),(dep[1],rng.randrange(2),nums[2],rng.randrange(3))]
    order=rng.sample(range(3),3);temps=[rng.randrange(len(pool)) for i in range(3)]
    g=[]
    for flip in range(3):
        toks=[];tags=[];idx=[];val=[]
        for h in order:
            d,side,n,state=things[h];state=flip if state is None else state
            base,v=('receive','received') if side==0 else ('send','sent')
            ss=pool[temps[h]][state].format(d=d,n=n,base=base,v=v)
            ss=ss.split()
            assert ss.count(str(n))==1
            idx.append(len(toks)+ss.index(str(n)));ss[ss.index(str(n))]='<num>';val.append(n)
            toks+=ss
            tags.append(0 if d!=dep[0] else 1 if state==1 else 2 if state==2 else 3+side)
        toks+=f'what was the net stock change for depot {dep[0]} ?'.split()
        flag=2 in tags
        total=sum(n*((t==3)-(t==4)) for n,t in zip(val,tags))
        g.append((toks,idx,val,tags,flag,total))
    groups.append(g)
 return groups
def fit(a,g):
 import torch
 from torch import nn
 from torch.nn import functional as F
 torch.set_num_threads(1);torch.manual_seed(a.seed);rng=random.Random(a.seed)
 vc={w:i+3 for i,w in enumerate(sorted({w for z in g['train'] for t,*_ in z for w in t if w not in ('alpha','beta','gamma','delta')}))}
 def batch(gs):
    b=[r for row in gs for r in row]
    n=max(len(r[0]) for r in b)
    def tok(s):
       local={}; ret=[]
       for w in s:
         if w in {'alpha','beta','gamma','delta','epsilon','zeta','iota','kappa'}:
            if w not in local:local[w]=len(local)+len(vc)+3
            ret.append(local[w])
         else:ret.append(vc.get(w,1))
       return ret+[0]*(n-len(s))
    return (torch.tensor([tok(r[0]) for r in b]),torch.tensor([len(r[0]) for r in b]),
       torch.tensor([r[1] for r in b]),torch.tensor([r[2] for r in b]).float(),
       torch.tensor([r[3] for r in b]),torch.tensor([r[4] for r in b]).float(),torch.tensor([r[5] for r in b]).float())
 class N(nn.Module):
    def __init__(self):
        super().__init__()
        self.e=nn.Embedding(len(vc)+7,25,padding_idx=0)
        self.r=nn.GRU(25,28,bidirectional=True,batch_first=True)
        self.head=nn.Sequential(nn.Linear(112,40),nn.GELU(),nn.Linear(40,5))
    def forward(self,x,n,p):
        z=nn.utils.rnn.pack_padded_sequence(self.e(x),n,batch_first=True,enforce_sorted=False)
        z=nn.utils.rnn.pad_packed_sequence(self.r(z)[0],batch_first=True)[0]
        ix=torch.arange(len(p))
        local=z[ix[:,None],p]; query=z[ix,n-3][:,None,:].expand_as(local)
        return self.head(torch.cat([local,query],-1))
 net=N();init=sha256(b''.join(v.detach().numpy().tobytes() for v in net.parameters())).hexdigest()
 opt=torch.optim.AdamW(net.parameters(),lr=.003)
 for _ in range(330):
    x,n,pos,vals,t,unk,total=batch(rng.sample(g['train'],14))
    opt.zero_grad(set_to_none=True)
    raw=net(x,n,pos);pr=raw.softmax(-1)
    u=(1-(1-pr[:,:,2]).prod(-1)).clamp(.0001,.9999)
    score=((pr[:,:,3]-pr[:,:,4])*vals).sum(-1)
    loss=.8*F.binary_cross_entropy(u,unk)+F.smooth_l1_loss(score[unk==0]/40,total[unk==0]/40)
    if a.arm=='tags':loss=loss+.55*F.cross_entropy(raw.flatten(0,1),t.flatten())
    loss.backward();opt.step()
 net.eval();metrics={}
 with torch.inference_mode():
    for k in ('familiar','new'):
        c=Counter()
        for i in range(0,90,10):
            x,n,pos,vals,t,u,truth=batch(g[k][i:i+10]);guess=net(x,n,pos).argmax(-1)
            up=(guess==2).any(-1);s=(((guess==3).float()-(guess==4).float())*vals).sum(-1)
            ok=((u==1)&up)|((u==0)&~up&(s==truth))
            c['exact_answer']+=ok.sum().item();c['fully_correct']+=ok.reshape(-1,3).all(1).sum().item()
            c['exact_tags']+=(t==guess).sum().item();c['known_false_unknown']+=((u==0)&up).sum().item()
            c['unknown_false_number']+=((u==1)&~up).sum().item()
        metrics[k]=dict(c,groups=90,rows=270)
 path=a.out.with_suffix('.pt');tmp=path.with_suffix('.tmp')
 torch.save(dict(model=net.state_dict(),vocab=vc,seed=a.seed,arm=a.arm),tmp);tmp.replace(path)
 return dict(metrics=metrics,weights_sha256=sha256(path.read_bytes()).hexdigest(),initialization_sha256=init,seed=a.seed,arm=a.arm,
             seals={k:sha256(json.dumps(v,separators=(',',':')).encode()).hexdigest() for k,v in g.items()})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--threads',type=int,required=True,choices=[1]);p.add_argument('--seed',type=int,required=True,choices=[29,61]);p.add_argument('--arm',required=True,choices=['answer','tags'])
 a=p.parse_args();g={k:make(k) for k in ('train','familiar','new')}
 atomic(a.out,fit(a,g))

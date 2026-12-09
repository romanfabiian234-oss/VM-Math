"""Attention-guided direction parsing on human source; gold cue available only at fit."""
import argparse,random
from hashlib import sha256
from pathlib import Path
from collections import Counter,defaultdict
from audit_nl4opt_bound_scope_v246 import build,lex
from experiment_queue import atomic,read
def train(a, data):
 import torch
 from torch import nn
 from torch.nn import functional as F
 torch.manual_seed(a.seed);torch.set_num_threads(1);rng=random.Random(a.seed)
 rows={s:[(rid,t,*q) for rid,t,role in docs for q in role] for s,docs in data.items()}
 c=Counter(w for r,t,*_ in rows['train'] for w in t);v={w:i+2 for i,w in enumerate(sorted(w for w,n in c.items() if n>=2))}
 mapping=defaultdict(Counter)
 for _,_,i,y,st,en,phrase,kind in rows['train']:
    mapping[tuple(x[0].casefold() for x in lex(phrase))][y]+=1
 def batch(rr):
    n=max(len(i[1]) for i in rr)
    xt=torch.tensor([[v.get(w,1) for w in r[1]]+[0]*(n-len(r[1])) for r in rr])
    return xt,torch.tensor([r[2] for r in rr]),torch.tensor([r[3] for r in rr]).float(),torch.tensor([r[4] for r in rr]),torch.tensor([r[5] for r in rr])
 class N(nn.Module):
    def __init__(self):
        super().__init__()
        self.e=nn.Embedding(len(v)+2,32,padding_idx=0)
        self.c=nn.Conv1d(32,32,5,padding=2)
        self.att=nn.Sequential(nn.Linear(97,32),nn.Tanh(),nn.Linear(32,1))
        self.out=nn.Sequential(nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
    def forward(self,t,k):
        e=self.e(t);z=torch.tanh(self.c(e.transpose(1,2)).transpose(1,2)+e)
        q=z[torch.arange(len(k)),k]
        qx=q[:,None,:].expand_as(z)
        dist=((torch.arange(t.shape[1])[None,:]-k[:,None])/20).clamp(-5,5).unsqueeze(-1)
        s=self.att(torch.cat([z,qx,z*qx,dist],-1)).squeeze(-1).masked_fill(t==0,-1e5)
        p=s.softmax(-1)
        return self.out(torch.cat([(z*p[:,:,None]).sum(1),q],-1)).squeeze(-1),p
 net=N();init=sha256(b''.join(x.detach().numpy().tobytes() for x in net.parameters())).hexdigest()
 opt=torch.optim.AdamW(net.parameters(),lr=.0025)
 aaa,bbb=([x for x in rows['train'] if x[3]==k] for k in (0,1))
 for _ in range(350):
    t,k,y,l,r=batch(rng.sample(aaa,9)+rng.sample(bbb,9));opt.zero_grad(set_to_none=True)
    s,p=net(t,k)
    loss=F.binary_cross_entropy_with_logits(s,y)
    if a.arm=='span':
        at=torch.arange(t.shape[1])[None,:]
        marked=((at>=l[:,None])&(at<r[:,None]))
        loss=loss-.30*((p*marked).sum(1).clamp_min(1e-8).log().mean())
    loss.backward();opt.step()
 net.eval();scores=Counter();out=defaultdict(list);heur=defaultdict(list)
 def reference(t,i):
    nearby=[]
    for phrase,dist in mapping.items():
        if len(phrase)==0 or len(dist)>1:continue
        for st in range(len(t)-len(phrase)+1):
            if tuple(t[st:st+len(phrase)])==phrase:nearby.append((abs(st-i),-len(phrase),st,next(iter(dist))))
    return min(nearby)[-1] if nearby else 0
 known={x[-2] for x in rows['train']}
 with torch.inference_mode():
    test=rows['test']
    for i in range(0,len(test),16):
        bb=test[i:i+16];t,k,y,l,r=batch(bb);s,p=net(t,k)
        for pred,target,loc,(rid,text,limit,_,st,en,ph,kind) in zip((s>=0).tolist(),y.tolist(),p.argmax(1).tolist(),bb):
            yv=int(target);wrong=reference(text,limit)!=yv
            scores[f'count_{yv}']+=1;scores[f'correct_{yv}']+=pred==yv
            scores[f'baseline_correct_{yv}']+=not wrong
            out[rid].append((yv,pred==yv));heur[rid].append((yv,not wrong))
            if ph not in known:scores['new_cue_n']+=1;scores['new_cue_correct']+=pred==yv
            scores['attention_peak_in_span']+=st<=loc<en
 def mix(d):
    arr=[v for v in d.values() if {y for y,c in v}=={0,1}]
    return dict(mixed_docs=len(arr),mixed_all_correct=sum(all(c for y,c in v) for v in arr))
 path=a.out.with_suffix('.pt');tmp=path.with_suffix('.tmp')
 torch.save(dict(state=net.state_dict(),vocab=v,arm=a.arm,seed=a.seed),tmp);tmp.replace(path)
 return dict(arm=a.arm,seed=a.seed,metrics=dict(scores),mixed=mix(out),heuristic=mix(heur),init_sha=init,weight_sha=sha256(path.read_bytes()).hexdigest(),updates=350)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('root','out','scope'):p.add_argument('--'+k,required=True,type=Path)
 p.add_argument('--seed',type=int,required=True,choices=(47,83));p.add_argument('--arm',choices=('direct','span'),required=True)
 p.add_argument('--threads',type=int,choices=(1,),required=True)
 a=p.parse_args();s,g=build(a.root)
 assert s['admitted'] and s==read(a.scope)
 atomic(a.out,dict(seals={k:v['seal'] for k,v in s['splits'].items()},**train(a,g)))

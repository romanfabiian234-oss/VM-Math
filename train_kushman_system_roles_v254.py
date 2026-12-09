"""Learn literal operand binding, deterministic exact two-variable replay."""
import argparse,re,random,json,itertools
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from audit_kushman_literal_system_v253 import build,PREFIX
from experiment_queue import atomic,read
def load_rows(source,mit,scope):
 rec,gs=build(source,mit);assert rec==read(scope) and rec['admitted']
 data={}
 with ZipFile(source) as z:
    for q in json.loads(z.read(PREFIX+'kushman.json')):data[q['iIndex']]=q['sQuestion']
 rows={}
 for k,rr in gs.items():
    rows[k]=[]
    for id,_,want,solution in rr:
        src=data[id]; rr0=[r.split() for r in re.split(r'\s+[.!?]\s+',src.strip())]
        seq=[];pos=[];vals=[]
        for ss in rr0:
            for word in ss:
                try: value=Fraction(word.replace(',',''))
                except (ValueError,ZeroDivisionError):value=None
                if value is not None:
                    pos.append(len(seq));seq.append('<num>');vals.append(value)
                else:
                    seq.extend(re.findall(r"[a-z]+(?:'[a-z]+)?|[^\w\s]",word.casefold()))
            seq.append('.')
        assert 4<=len(vals)<=20 and len(set(want))==4 and max(want)<len(vals)
        ans=[Fraction(x) for x in solution]
        assert replay(vals,want)==ans
        rows[k].append((seq,pos,vals,want,ans))
 return rows
def replay(vals,roles):
 n,a,b,c=[vals[i] for i in roles]
 if a==b:return None
 p=(c-b*n)/(a-b)
 return sorted([p,n-p])
def fit(cfg,rows):
 import torch,math
 from torch import nn
 from torch.nn import functional as F
 torch.set_num_threads(1);torch.manual_seed(cfg.seed);rg=random.Random(cfg.seed)
 vg=Counter(w for s,*_ in rows['train'] for w in s);v={w:i+2 for i,w in enumerate(sorted(t for t,c in vg.items() if c>=2))}
 class N(nn.Module):
    def __init__(self):
        super().__init__()
        self.e=nn.Embedding(len(v)+2,30,padding_idx=0)
        self.conv=nn.Conv1d(30,32,7,padding=3)
        self.h=nn.Sequential(nn.Linear(67,40),nn.GELU(),nn.Linear(40,4))
    def forward(self,x,m,idxs,b,num):
        e=F.gelu(self.conv(self.e(x).transpose(1,2))).transpose(1,2)
        avg=(e*m[:,:,None]).sum(1)/m.sum(1,keepdim=True)
        ctx=e[torch.arange(len(e))[:,None],idxs]
        out=self.h(torch.cat([ctx,avg[:,None,:].expand_as(ctx),num],-1))
        return out.masked_fill(~b[:,:,None],-1e5)
 def preprocess(seq):
    n=max(len(r[0]) for r in seq);k=max(len(r[2]) for r in seq)
    t=torch.tensor([[v.get(t,1) for t in q[0]]+[0]*(n-len(q[0])) for q in seq])
    p=torch.tensor([q[1]+[0]*(k-len(q[1])) for q in seq]);m=torch.tensor([[1]*len(q[1])+[0]*(k-len(q[1])) for q in seq],dtype=torch.bool)
    feats=[]
    for s,pp,vv,w,ans in seq:
        feat=[[math.log1p(abs(float(x)))/10, i/max(1,len(vv)-1), sum(y<x for y in vv)/len(vv)] for i,x in enumerate(vv)]
        feats.append(feat+[[0,0,0]]*(k-len(feat)))
    return (t,t!=0,p,m,torch.tensor(feats)), torch.tensor([q[3] for q in seq])
 pool={}
 for q in rows['train']+rows['held']:
    k=len(q[2])
    if k in pool:continue
    pool[k]=torch.tensor([c for c in itertools.permutations(range(k),4) if c[1]<c[2]])
 def tuple_scores(z,t):
    return z[t,torch.arange(4)[None,:]].sum(-1)
 net=N();init=sha256(b''.join(v.detach().numpy().tobytes() for v in net.parameters())).hexdigest()
 opt=torch.optim.AdamW(net.parameters(),lr=.003)
 for _ in range(320):
    sub=rg.sample(rows['train'],12);x,y=preprocess(sub);opt.zero_grad(set_to_none=True);z=net(*x)
    if cfg.arm=='local':ls=F.cross_entropy(z,y)
    else:
        ls=torch.stack([torch.logsumexp(tuple_scores(z[i],pool[len(r[2])]),dim=0)-z[i][y[i],torch.arange(4)].sum() for i,r in enumerate(sub)]).mean()
    ls.backward();opt.step()
 net.eval(); c=Counter()
 with torch.inference_mode():
    for r in rows['held']:
        wx,y=preprocess([r]);l=net(*wx)[0];x,p,vals,role,ans=r
        combos=pool[len(vals)]
        pick=combos[tuple_scores(l,combos).argmax()].tolist()
        rule=sorted(range(len(vals)),key=lambda i:(vals[i],i))
        small=[rule[-2],*sorted(rule[:2]),rule[-1]]
        c['documents']+=1;c['exact_plan']+=pick==role;c['exact_answer']+=replay(vals,pick)==ans
        c['rule_plan']+=small==role;c['rule_answer']+=replay(vals,small)==ans
        c['gold_replay']+=replay(vals,role)==ans
        c['count_role']+=pick[0]==role[0];c['cost_role']+=pick[3]==role[3]
        c['rates_pair']+=pick[1:3]==role[1:3]
        c['uniform_plan_expected']+=Fraction(1,len(combos))
 path=cfg.out.with_suffix('.pt');tmp=path.with_suffix('.tmp')
 torch.save(dict(model=net.state_dict(),vocab=v,arm=cfg.arm,seed=cfg.seed),tmp);tmp.replace(path)
 d=dict(c);d['uniform_plan_expected']=str(d['uniform_plan_expected'])
 return dict(metrics=d,seed=cfg.seed,arm=cfg.arm,train=len(rows['train']),initialization_sha=init,weight_sha=sha256(path.read_bytes()).hexdigest())
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('source','mit','scope','out'):p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--threads',required=True,choices=[1],type=int);p.add_argument('--seed',required=True,choices=[53,97],type=int);p.add_argument('--arm',required=True,choices=['joint','local'])
 a=p.parse_args();rows=load_rows(a.source,a.mit,a.scope)
 atomic(a.out,dict(held_seal=read(a.scope)['seal']['held'],**fit(a,rows)))

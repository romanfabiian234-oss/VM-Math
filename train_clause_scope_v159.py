"""Matched order-versus-bag provenance classification, with no inherited weights."""
import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter
from itertools import product
from pathlib import Path

import torch
from experiment_queue import atomic

TRAIN = (
    'now {new} , formerly {old}',
    'the ruling had been {old} but is now {new}',
    'initially {old} ; revised to {new}',
    'quoted as {old} ; live status is {new}',
    'the latest assessment says {new} ; the old one says {old}',
    'yesterday {old} ; now it is marked {new}',
)
HELD = (
    ('reordered', 'formerly it was {old} ; now the status reads {new}'),
    ('reordered', 'the value is {new} according to the latest status , but {old} according to the old assessment'),
    ('correction', 'the new report revised the entry to {new} from {old}'),
    ('quote', 'in the live ruling it is {new} , despite the quoted note saying {old}'),
    ('unknown anchor', 'the decisive status is {new} ; the superseded status was {old}'),
    ('unknown label', 'now {new} after formerly being {old}'),
)
YES = ('confirmed', 'approved', 'accepted')
NO = ('disputed', 'rejected', 'withdrawn')
WORD = re.compile(r'[a-z]+|[;,]')
STEPS = 250
SEEDS = (37,83)

def tokens(s):
    return WORD.findall(s)

def training():
    rows=[]
    for template,pos,neg,subject in product(TRAIN,YES,NO,
                                            ('gauge','record','report','entry','flag','reading')):
        for label in (0,1):
            new,old=(pos,neg) if label else (neg,pos)
            rows.append((subject+' '+template.format(new=new,old=old),label))
    return rows

def held():
    out=[]
    rng=random.Random(81773)
    for family,(kind,template) in enumerate(HELD):
        for group in range(12):
            pos,neg=(('ratified','revoked') if kind=='unknown label' else
                     (YES[group%3],NO[(group//3)%3]))
            t=rng.randint(2000,8000)
            vals=[t-1-rng.randint(0,99),t+1+rng.randint(0,99)]
            reverse=group%2==1
            for case,states in enumerate(((1,0),(0,1),(1,1),(0,0))):
                items=[]
                for i,state in enumerate(states):
                    new,old=(pos,neg) if state else (neg,pos)
                    items.append((template.format(new=new,old=old),vals[i],state))
                if reverse:
                    items.reverse()
                out.append((kind,(family,group),case,t,tuple(items)))
    return out

def vocab():
    words=sorted({w for line,_ in training() for w in tokens(line)})
    return {w:i+2 for i,w in enumerate(words)}

def encode(lines,ordered):
    v=vocab(); ids=[[v.get(w,1) for w in tokens(s)] for s in lines]
    if not ordered: ids=[sorted(row) for row in ids]
    lengths=torch.tensor([len(row) for row in ids],dtype=torch.long)
    pad=torch.zeros((len(ids),int(lengths.max())),dtype=torch.long)
    for i,row in enumerate(ids):
        pad[i,:len(row)]=torch.tensor(row)
    return pad,lengths

class Classifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=torch.nn.Embedding(len(vocab())+2,16,padding_idx=0)
        self.gru=torch.nn.GRU(16,20,batch_first=True)
        self.head=torch.nn.Linear(20,2)
    def forward(self,x,length):
        h,_=self.gru(self.emb(x))
        return self.head(h[torch.arange(len(h)),length-1])

def read(p):
    return json.loads(p.read_text())

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(path,obj):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)

def fit(a):
    start=time.process_time()
    torch.manual_seed(a.seed)
    g=torch.Generator().manual_seed(a.seed+136)
    rows=training()
    x,m=encode([v[0] for v in rows],a.arm=='ordered')
    y=torch.tensor([v[1] for v in rows])
    net=Classifier(); opt=torch.optim.AdamW(net.parameters(),lr=.012)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    ck=a.out.parent/'resume.pt'
    contract=dict(code=digest(Path(__file__)),seed=a.seed,arm=a.arm,steps=STEPS)
    first=0
    if a.resume:
        old=torch.load(ck,weights_only=True)
        if old['contract']!=contract:
            raise ValueError('scope checkpoint contract changed')
        net.load_state_dict(old['net']);opt.load_state_dict(old['opt'])
        g.set_state(old['rng']);first=old['step']
    for step in range(first+1,STEPS+1):
        i=torch.randint(len(y),(48,),generator=g)
        loss=torch.nn.functional.cross_entropy(net(x[i],m[i]),y[i])
        opt.zero_grad();loss.backward();opt.step()
        if step%50==0:
            save(ck,dict(contract=contract,net=net.state_dict(),opt=opt.state_dict(),rng=g.get_state(),step=step))
    w=a.out.parent/'weights.pt';save(w,net.state_dict())
    with torch.inference_mode():
        tr=int((net(x,m).argmax(1)==y).sum())
    atomic(a.out,dict(fit_rows=len(y),train_exact=tr,contract=contract,weights_sha256=digest(w),
                      parameters=sum(p.numel() for p in net.parameters()),cpu_seconds=time.process_time()-start))

def score(pred,rows):
    metrics=Counter();groups={}
    def active(x):
        i=[j for j,v in enumerate(x) if v==1]
        return i[0] if len(i)==1 else None
    for (kind,group,case,t,items),pd in zip(rows,pred,strict=True):
        want=tuple(i[2] for i in items)
        got,truth=active(pd),active(want)
        def branch(k):
            return None if k is None else int(items[k][1]>=t)
        exact=tuple(pd)==want
        groups[group]=groups.get(group,True) and exact
        metrics['roles_exact']+=exact
        metrics['active_pointer_exact']+=got==truth
        metrics['branch_exact']+=branch(got)==branch(truth)
        metrics['unwarranted_abstention']+=got is None and truth is not None
        metrics['unwarranted_decision']+=got is not None and truth is None
        metrics['total '+kind]+=1
        metrics['exact '+kind]+=exact
    return dict(metrics,groups=len(groups),all_four=sum(groups.values()))

def evaluate(a):
    rows=held()
    lines=[x[0] for row in rows for x in row[4]]
    result={}
    for arm in ('ordered','bag'):
        x,m=encode(lines,arm=='ordered')
        for seed in SEEDS:
            folder=a.state/f'v159-clause-{arm}-{seed}'
            w=folder/'weights.pt'
            if digest(w)!=read(folder/'result.json')['weights_sha256']:
                raise ValueError('weight hash mismatch')
            net=Classifier().eval();net.load_state_dict(torch.load(w,weights_only=True))
            with torch.inference_mode():
                pred=net(x,m).argmax(1).reshape(-1,2).tolist()
            result[f'{arm}-{seed}']=score(pred,rows)
    gain=min(result[f'ordered-{s}']['all_four']-result[f'bag-{s}']['all_four'] for s in SEEDS)
    atomic(a.out,dict(rows=len(rows),result=result,minimum_group_gain=gain,
                      held_sha256=hashlib.sha256(repr(rows).encode()).hexdigest()))

def diagnostic(a):
    result=read(a.state/'v160-clause-held.json')['result']
    metrics={}
    for name,r in result.items():
        metrics[name]={'seen_label_overall':sum(r['exact '+x] for x in ('reordered','correction','quote','unknown anchor')),
                       'unknown_label':r['exact unknown label'],
                       'over_abstain':r['unwarranted_abstention'],
                       'unsafe_decision':r['unwarranted_decision']}
    atomic(a.out,dict(metrics=metrics,scope='decomposition of frozen results, not an additional training or benchmark'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path);p.add_argument('--state',required=True,type=Path)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    p.add_argument('--mode',choices=('fit','eval','diag'),required=True)
    p.add_argument('--arm',choices=('ordered','bag'));p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();torch.set_num_threads(a.threads)
    {'fit':fit,'eval':evaluate,'diag':diagnostic}[a.mode](a)

"""Test span-level auxiliary supervision under held clause recombinations."""
import argparse
import hashlib
import random
import time
from collections import Counter
from pathlib import Path

import torch
from experiment_queue import atomic
from train_clause_scope_v159 import (TRAIN, YES, NO, encode, tokens, vocab, read, save, digest)

HELD = (
    ('current first', 'the latest entry reads {new} but the old report was {old}'),
    ('archive first', 'formerly {old} in the report ; the live entry is {new}'),
    ('correction', 'the ruling revised the old status {old} to {new}'),
    ('quote plus archive', 'old report {old} ; the live status is {new} ; quoted ruling {extra}'),
)
SEEDS = (37,83)
STEPS = 250

def fixture(test):
    rng=random.Random(18076 if test else 77029)
    specs=HELD if test else tuple(('train',t) for t in TRAIN)
    rows=[]
    for f,(kind,tpl) in enumerate(specs):
        for g in range(18 if test else 27):
            a,b=YES[g%3],NO[(g//3)%3]
            vals=[3100+rng.randint(0,99),4100+rng.randint(0,99)]
            for k,labels in enumerate(((1,0),(0,1),(1,1),(0,0))):
                pair=[]
                for label,v in zip(labels,vals,strict=True):
                    new,old=(a,b) if label else (b,a)
                    extra=YES[(g+1)%3] if g%2==0 else NO[(g//3+1)%3]
                    text=tpl.format(new=new,old=old,extra=extra)
                    if not test: text=('flag' if g%2 else 'entry')+' '+text
                    pos=tokens(text).index(new)
                    assert tokens(text).count(new)==1
                    pair.append((text,label,pos,v))
                if g%2: pair.reverse()
                rows.append((kind,(f,g),k,tuple(pair)))
    return rows

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=torch.nn.Embedding(len(vocab())+2,16,padding_idx=0)
        self.rnn=torch.nn.GRU(16,16,batch_first=True,bidirectional=True)
        self.pick=torch.nn.Linear(32,1)
        self.decision=torch.nn.Linear(32,2)
    def forward(self,x,length):
        packed=torch.nn.utils.rnn.pack_padded_sequence(self.emb(x),length,batch_first=True,enforce_sorted=False)
        h,_=self.rnn(packed)
        h,_=torch.nn.utils.rnn.pad_packed_sequence(h,batch_first=True)
        m=torch.arange(h.size(1))[None,:]<length[:,None]
        pick=self.pick(h).squeeze(2).masked_fill(~m,-1e9)
        logits=(self.decision(h)*pick.softmax(1)[:,:,None]).sum(1)
        return logits,pick

def fit(a):
    time0=time.process_time()
    torch.manual_seed(a.seed)
    gen=torch.Generator().manual_seed(a.seed+318)
    rows=[x for r in fixture(False) for x in r[3]]
    x,l=encode([v[0] for v in rows],True)
    y=torch.tensor([v[1] for v in rows]);z=torch.tensor([v[2] for v in rows])
    net=Model()
    opt=torch.optim.AdamW(net.parameters(),lr=.01)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    ck=a.out.parent/'resume.pt'
    contract=dict(code=digest(Path(__file__)), inherited_tokenizer_source=digest(Path('train_clause_scope_v159.py')),arm=a.arm,seed=a.seed,steps=STEPS)
    first=0
    if a.resume:
        old=torch.load(ck,weights_only=True)
        if old['contract']!=contract: raise ValueError('invalid checkpoint contract')
        net.load_state_dict(old['net']);opt.load_state_dict(old['opt']);gen.set_state(old['rng']);first=old['step']
    for i in range(first+1,STEPS+1):
        j=torch.randint(len(x),(32,),generator=gen)
        logit,ptr=net(x[j],l[j])
        loss=torch.nn.functional.cross_entropy(logit,y[j])
        loss+= (0.7 if a.arm=='span' else 0.0)*torch.nn.functional.cross_entropy(ptr,z[j])
        opt.zero_grad();loss.backward();opt.step()
        if i%50==0:save(ck,dict(net=net.state_dict(),opt=opt.state_dict(),rng=gen.get_state(),step=i,contract=contract))
    w=a.out.parent/'weights.pt';save(w,net.state_dict())
    atomic(a.out,dict(fit_rows=len(rows),weights_sha256=digest(w),params=sum(v.numel() for v in net.parameters()),
                      cpu_seconds=time.process_time()-time0,contract=contract))

def evaluate(a):
    rows=fixture(True)
    x,l=encode([q[0] for r in rows for q in r[3]],True)
    result={}
    for arm,seed in ((arm,seed) for arm in ('span','plain') for seed in SEEDS):
        d=a.state/f'v162-pointer-{arm}-{seed}'
        w=d/'weights.pt'
        if read(d/'result.json')['weights_sha256']!=digest(w): raise ValueError('frozen model changed')
        net=Model().eval();net.load_state_dict(torch.load(w,weights_only=True))
        with torch.inference_mode():
            lgt,ptr=net(x,l)
            y=lgt.argmax(1).reshape(-1,2).tolist()
            p=ptr.argmax(1).reshape(-1,2).tolist()
        c=Counter();groups={}
        for (kind,group,k,items),pred,sel in zip(rows,y,p,strict=True):
            target=[q[1] for q in items]
            flags=[q[2] for q in items]
            expected=[i for i,v in enumerate(target) if v]
            found=[i for i,v in enumerate(pred) if v]
            correct=target==pred
            c['status_exact']+=correct
            c['span_exact']+=flags==sel
            c['both_exact']+=flags==sel and correct
            c['exact '+kind]+=correct
            exp=None if len(expected)!=1 else int(items[expected[0]][3]>=4000)
            val=None if len(found)!=1 else int(items[found[0]][3]>=4000)
            c['branch_exact']+=val==exp
            c['unwarranted_decision']+=len(expected)!=1 and len(found)==1
            c['unwarranted_abstention']+=len(expected)==1 and len(found)!=1
            groups[group]=groups.get(group,True) and correct
        result[f'{arm}-{seed}']=dict(c,groups=len(groups),all_four=sum(groups.values()))
    gain=min(result[f'span-{s}']['all_four']-result[f'plain-{s}']['all_four'] for s in SEEDS)
    decision_delta=max(result[f'span-{s}']['unwarranted_decision']-result[f'plain-{s}']['unwarranted_decision'] for s in SEEDS)
    atomic(a.out,dict(rows=len(rows),result=result,minimum_gain=gain,no_new_wrong_decisions=int(decision_delta<=0),
                      held_sha256=hashlib.sha256(repr(rows).encode()).hexdigest()))

def diagnostic(a):
    r=read(a.state/'v163-pointer-held.json')
    summary={k:{x:v for x,v in d.items() if x in ('span_exact','both_exact','status_exact','unwarranted_decision','unwarranted_abstention')} for k,d in r['result'].items()}
    atomic(a.out,dict(summary=summary,scope='Separate evidence selection from clause and branch correctness.'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path);p.add_argument('--state',required=True,type=Path)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    p.add_argument('--mode',choices=('fit','eval','diag'),required=True)
    p.add_argument('--arm',choices=('span','plain'));p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();torch.set_num_threads(a.threads)
    {'fit':fit,'eval':evaluate,'diag':diagnostic}[a.mode](a)

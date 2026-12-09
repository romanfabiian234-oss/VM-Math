"""Matched joint vs factorized evidence-cardinality/pointer training from scratch."""
import argparse
from collections import Counter
import hashlib
import random
from itertools import product
from pathlib import Path

import torch
import torch.nn.functional as F
from experiment_queue import atomic
from train_clause_scope_v159 import digest, read, save
from train_raw_quantity_v165 import tok

TRAIN = (
    ('archive {a}, use {b}; file {d}', 'use {a}, archive {b}; file {d}', 'confirm {a} and {b}; file {d}', 'archive {a} and {b}; file {d}'),
    ('record {d}: confirmed {a}, rejected {b}', 'record {d}: rejected {a}, confirmed {b}', 'record {d}: confirmed {a}, confirmed {b}', 'record {d}: rejected {a}, rejected {b}'),
    ('in case {d}, reading {a} is current, {b} is historical', 'in case {d}, reading {a} is historical, {b} is current', 'in case {d}, readings {a} and {b} are both current', 'in case {d}, readings {a} and {b} are both historical'),
    ('reading {a} replaced reading {b}; note {d}', 'reading {a} was replaced by reading {b}; note {d}', 'reading {a} and reading {b} both apply; note {d}', 'reading {a} and reading {b} neither apply; note {d}'),
    ('for file {d}, do not use {a}, use {b}', 'for file {d}, use {a}, do not use {b}', 'for file {d}, use {a} and use {b}', 'for file {d}, do not use {a} or {b}'),
    ('quoted {a}, but used {b} in file {d}', 'used {a}, but quoted {b} in file {d}', 'used {a} as well as {b} in file {d}', 'quoted {a} as well as {b} in file {d}'),
)
HELD = (
    ('in dispatch {d}, {a} is no longer in force, whereas {b} still applies', 'in dispatch {d}, {a} is still in force, whereas {b} no longer applies', 'in dispatch {d}, {a} is still in force, and {b} also applies', 'in dispatch {d}, {a} is no longer in force, and {b} no longer applies'),
    ('although {a} appears in the old reading, {b} was the reading entered as current; packet {d}', 'although {a} appears in the current reading, {b} was the reading entered as old; packet {d}', 'although {a} appears in one current reading, {b} also appears in a current reading; packet {d}', 'although {a} appears in one old reading, {b} also appears in an old reading; packet {d}'),
    ('for docket {d}, {a} is the earlier quote; take {b} as the accepted figure', 'for docket {d}, take {a} as the accepted figure; {b} is the earlier quote', 'for docket {d}, take {a} as accepted; {b} has also been accepted independently', 'for docket {d}, {a} is merely a quote; {b} is also only a quote'),
    ('the note with marker {d} says {a} was not cleared but {b} was cleared', 'the note with marker {d} says {a} was cleared but {b} was not cleared', 'the note with marker {d} says {a} was cleared and {b} was cleared independently', 'the note with marker {d} says {a} was not cleared and {b} was not cleared'),
    ('the clerk entered {a} only as a superseded figure and {b} as the live count in dossier {d}', 'the clerk entered {a} as the live count and {b} only as a superseded figure in dossier {d}', 'the clerk entered {a} as a live count and {b} separately as another live count in dossier {d}', 'the clerk entered {a} as a superseded figure and {b} also as a superseded figure in dossier {d}'),
)
B_FIRST = {0, 4, 5}
SEEDS = (37,83)
STEPS = 260

def rows(held):
    rng=random.Random(531932 if held else 364827)
    for fi, family in enumerate(HELD if held else TRAIN):
        for group in range(12 if held else 18):
            t=rng.randrange(1000,8000) if held else rng.randrange(200,600)
            a,b=t-rng.randrange(1,30),t+rng.randrange(1,30)
            if group%2: a,b=b,a
            d=t+67
            positive = (b,a) if held or fi in B_FIRST else (a,b)
            for k, template in enumerate(family):
                words=tok(template.format(a=a,b=b,d=d))
                ns=[int(w) for w in words if w.isdigit()]
                assert len(ns)==3 and len(set(ns))==3
                pointer=ns.index(positive[k]) if k<2 else -1
                state=(1,1,2,0)[k]
                answer=(17 if ns[pointer]>=t else 6) if state==1 else -1
                yield words, pointer, state, answer, fi, group, ns, t

def inputs(xs):
    vocab={w:i+3 for i,w in enumerate(sorted({w for r,*_ in rows(False) for w in r if not w.isdigit()}))}
    ls=torch.tensor([len(r[0]) for r in xs]); token=torch.zeros(len(xs),int(ls.max()),dtype=torch.long)
    slots=[]
    for i,(r,*_) in enumerate(xs):
        token[i,:len(r)]=torch.tensor([2 if w.isdigit() else vocab.get(w,1) for w in r])
        slots.append([j for j,w in enumerate(r) if w.isdigit()])
    return token,ls,torch.tensor(slots),len(vocab)+3

class Net(torch.nn.Module):
    def __init__(self,vocab):
        super().__init__()
        self.emb=torch.nn.Embedding(vocab,18,padding_idx=0)
        self.rnn=torch.nn.GRU(18,20,batch_first=True,bidirectional=True)
        self.rank=torch.nn.Linear(40,1)
        self.card=torch.nn.Sequential(torch.nn.Linear(80,16),torch.nn.Tanh(),torch.nn.Linear(16,3))
    def forward(self,x,ls,slots):
        z=torch.nn.utils.rnn.pack_padded_sequence(self.emb(x),ls,batch_first=True,enforce_sorted=False)
        z,_=self.rnn(z)
        z,_=torch.nn.utils.rnn.pad_packed_sequence(z,batch_first=True)
        mention=z[torch.arange(len(z))[:,None],slots]
        pooled=torch.cat((mention.mean(1),mention.amax(1)),1)
        rank=self.rank(mention).squeeze(-1)
        card=self.card(pooled)
        joint=torch.cat((card[:,[0,2]],rank+card[:,1,None]),1)
        return rank,card,joint

def predict(arm,rank,card,joint):
    if arm=='factor':
        state=card.argmax(1)
    else:
        selected=joint.argmax(1)
        state=torch.where(selected>=2,1,selected*2)
    pp=rank.argmax(1)
    return state,torch.where(state==1,pp,-1),pp

def fit(a):
    torch.manual_seed(a.seed); gen=torch.Generator().manual_seed(a.seed+952)
    train=list(rows(False)); x,ls,slots,v=inputs(train); net=Net(v)
    target=torch.tensor([r[1] for r in train]); state=torch.tensor([r[2] for r in train])
    joint_target=torch.where(state==1,target+2,state//2)
    opt=torch.optim.AdamW(net.parameters(),lr=.012)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    ck=a.out.with_name('resume.pt')
    stamp=dict(seed=a.seed,arm=a.arm,steps=STEPS,sha=digest(Path(__file__)))
    start=0
    if a.resume:
        saved=torch.load(ck,weights_only=True)
        if saved['stamp']!=stamp: raise ValueError('resume contract changed')
        net.load_state_dict(saved['net']);opt.load_state_dict(saved['opt']);gen.set_state(saved['rng']);start=saved['step']
    for step in range(start+1,STEPS+1):
        i=torch.randint(len(x),(36,),generator=gen)
        rank,card,joint=net(x[i],ls[i],slots[i])
        if a.arm=='factor':
            unique=state[i]==1
            loss=F.cross_entropy(card,state[i])+F.cross_entropy(rank[unique],target[i][unique],reduction='sum')/max(1,int(unique.sum()))
        else:
            loss=F.cross_entropy(joint,joint_target[i])
        opt.zero_grad();loss.backward();opt.step()
        if step%65==0:
            save(ck,dict(stamp=stamp,step=step,net=net.state_dict(),opt=opt.state_dict(),rng=gen.get_state()))
    w=a.out.with_name('weights.pt')
    save(w,net.state_dict())
    atomic(a.out,dict(stamp=stamp,rows=len(train),weights_sha256=digest(w),parameters=sum(p.numel() for p in net.parameters())))

def evaluation(a):
    held=list(rows(True));x,ls,slots,v=inputs(held); out={}
    for arm,seed in product(('joint','factor'),SEEDS):
        root=a.state/f'v170-{arm}-{seed}'
        w=root/'weights.pt'
        if digest(w)!=read(root/'result.json')['weights_sha256']: raise ValueError('changed weights')
        net=Net(v).eval();net.load_state_dict(torch.load(w,weights_only=True))
        with torch.inference_mode():
            state,ptr,rank=(t.tolist() for t in predict(arm,*net(x,ls,slots)))
        counts=Counter();groups={}
        for rr,s,p,z in zip(held,state,ptr,rank,strict=True):
            _,j,k,answer,f,g,ns,t=rr
            got=(17 if ns[p]>=t else 6) if p>=0 else -1
            counts['state']+=k==s
            counts['pointer']+=j==p
            counts['answer']+=got==answer
            counts['forced_unique_rank']+=k==1 and j==z
            counts['false_number']+=k!=1 and p>=0
            counts['missed_unique']+=k==1 and p<0
            counts[f'family_{f}_pointer']+=j==p
            groups[f,g]=groups.get((f,g),True) and s==k and p==j and got==answer
        out[f'{arm}-{seed}']=dict(counts,complete_groups=sum(groups.values()),groups=len(groups))
    gain=[out[f'factor-{s}']['complete_groups']-out[f'joint-{s}']['complete_groups'] for s in SEEDS]
    decision=min(gain)>=6 and all(out[f'factor-{s}']['false_number']<=out[f'joint-{s}']['false_number'] and out[f'factor-{s}']['answer']>out[f'joint-{s}']['answer'] for s in SEEDS)
    atomic(a.out,dict(rows=len(held),held_sha256=hashlib.sha256(repr(held).encode()).hexdigest(),out=out,group_gains=gain,advance=int(decision)))

def diagnose(a):
    r=read(a.state/'v171-grounding-held.json')
    atomic(a.out,dict(
        verdict=('independent natural-text confirmation required' if r['advance'] else 'no promotion from authored contrasts'),
        per_arm={arm:dict(ranking_errors=120-m['forced_unique_rank'],cardinality_errors=r['rows']-m['state'],unsafe_number=m['false_number']) for arm,m in r['out'].items()},
        no_additional_fit=True))

def preflight():
    tr=list(rows(False)); h=list(rows(True))
    assert not {tuple(r[0]) for r in tr}&{tuple(r[0]) for r in h}
    assert all(Counter((row[2] for row in data))=={0:len(data)//4,1:len(data)//2,2:len(data)//4} for data in (tr,h))
    assert all(Counter(r[1] for r in data if r[2]==1)[-1]==0 for data in (tr,h))
    print(dict(train=len(tr),held=len(h),held_seal=hashlib.sha256(repr(h).encode()).hexdigest(),
               unique_slots=dict(Counter(r[1] for r in h if r[2]==1))))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=('fit','eval','diag','preflight'),required=True)
    p.add_argument('--out',type=Path);p.add_argument('--state',type=Path)
    p.add_argument('--arm',choices=('joint','factor'));p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--threads',type=int,choices=(1,),required=True);p.add_argument('--resume',action='store_true')
    a=p.parse_args();torch.set_num_threads(a.threads)
    if a.mode=='preflight': preflight()
    else: {'fit':fit,'eval':evaluation,'diag':diagnose}[a.mode](a)

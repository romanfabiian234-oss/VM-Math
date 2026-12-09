"""Recover the current numeric mention directly from an unsegmented document."""
import argparse
import hashlib
import random
import re
import time
from collections import Counter
from itertools import product
from pathlib import Path

import torch
from experiment_queue import atomic
from train_clause_scope_v159 import digest, read, save

TOKEN = re.compile(r'\d+|[a-z]+|[;,.:"]')
TRAIN = (
    ('current {a} ; archive {b} ; ticket {d}', 'current {b} ; archive {a} ; ticket {d}'),
    ('reading {a} replaced {b} in record {d}', 'reading {a} was replaced by {b} in record {d}'),
    ('quoted {a} but confirmed {b} ; record {d}', 'confirmed {a} but quoted {b} ; record {d}'),
    ('order {d} ; live {a} and old {b}', 'order {d} ; old {a} and live {b}'),
    ('current {a} and archived {b} ; reference {d}', 'archived {a} and current {b} ; reference {d}'),
    ('report {d} confirmed {a} ; rejected {b}', 'report {d} rejected {a} ; confirmed {b}'),
)
HELD = (
    ('basic reorder', 'the archive showed {a} but the current reading is {b} in ticket {d}', 'the current reading is {a} and the archive showed {b} in ticket {d}', (1,0)),
    ('correction', 'report {d} says {a} was replaced by the confirmed reading {b}', 'report {d} says the confirmed reading {a} replaced {b}', (1,0)),
    ('quote scope', 'record {d} quoted "{a}" but separately confirmed {b}', 'record {d} confirmed {a}, quoting the old reading "{b}"', (1,0)),
    ('reversed relative clause', '{a} is the reading which replaced {b} after reference {d}', '{a} is the reading which {b} replaced after reference {d}', (0,1)),
    ('double negation', 'report {d} says {a} was not rejected but {b} was rejected', 'report {d} says {a} was rejected but {b} was not rejected', (0,1)),
)
STEPS=260
SEEDS=(37,83)
def tok(t): return TOKEN.findall(t.lower())

def data(test):
    rng=random.Random(90038 if test else 71036)
    out=[]
    templates=HELD if test else [(str(i),x,y,((1,0) if i == 2 else (0,1))) for i,(x,y) in enumerate(TRAIN)]
    for f,(family,s1,s2,choices) in enumerate(templates):
        for g in range(12 if test else 18):
            t=rng.randint(2000,9000) if test else rng.randint(100,700)
            av,bv=t-rng.randint(1,22),t+rng.randint(1,23)
            # Swap numeric magnitudes, not the lexical labels or role indices.
            if g%2: av,bv=bv,av
            dv=t+43
            numbers=(av,bv)
            if test:
                prefix= ('in ticket {d}, both {a} and {b} remain confirmed independently' if family=='basic reorder'
                         else 'report {d} confirmed both {a} and {b} but the readings disagree')
                miss='in record {d}, the archive listed {a} and {b} with no confirmed current reading'
            else:
                prefix='report {d} ; current {a} and current {b} disagree'
                miss='report {d} ; archive {a} and archive {b} ; no current reading'
            for case,(src,active) in enumerate(((s1,(choices[0],)),(s2,(choices[1],)),(prefix,(0,1)),(miss,()))):
                sent=src.format(a=av,b=bv,d=dv)
                positions=[int(w) for w in tok(sent) if w.isdigit()]
                labels=tuple(int(v in [numbers[k] for k in active]) for v in positions)
                selected=(labels.index(1)+1) if sum(labels)==1 else 0
                out.append((sent,t,labels,selected,(f,g),family,case))
    return out

def vocabulary():
    words=sorted({v for row in data(False) for v in tok(row[0]) if not v.isdigit()})
    return {w:i+3 for i,w in enumerate(words)}
def encode(rows):
    v=vocabulary(); docs=[tok(row[0]) for row in rows]
    lengths=torch.tensor([len(d) for d in docs])
    x=torch.zeros(len(docs),int(lengths.max()),dtype=torch.long)
    nums=[]; role=[]; selected=[]
    for i,(d,row) in enumerate(zip(docs,rows,strict=True)):
        n=[j for j,t in enumerate(d) if t.isdigit()]
        assert len(n)==3
        x[i,:len(d)]=torch.tensor([2 if t.isdigit() else v.get(t,1) for t in d])
        nums.append(n);role.append(row[2]);selected.append(row[3])
    return x,lengths,torch.tensor(nums),torch.tensor(role,dtype=torch.float),torch.tensor(selected)

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=torch.nn.Embedding(len(vocabulary())+3,18,padding_idx=0)
        self.rnn=torch.nn.GRU(18,20,batch_first=True,bidirectional=True)
        self.active=torch.nn.Linear(40,1)
        self.none=torch.nn.Sequential(torch.nn.Linear(3,12),torch.nn.Tanh(),torch.nn.Linear(12,1))
    def forward(self,x,ln,nums):
        packed=torch.nn.utils.rnn.pack_padded_sequence(self.emb(x),ln,batch_first=True,enforce_sorted=False)
        h,_=self.rnn(packed)
        h,_=torch.nn.utils.rnn.pad_packed_sequence(h,batch_first=True)
        status=self.active(h[torch.arange(len(h))[:,None],nums]).squeeze(2)
        nn=self.none(status.sort(1).values)
        return torch.cat((nn,status),dim=1),status

def fit(a):
    ts=time.process_time()
    torch.manual_seed(a.seed)
    g=torch.Generator().manual_seed(a.seed+523)
    x,ln,num,role,pick=encode(data(False))
    model=Model();opt=torch.optim.AdamW(model.parameters(),lr=.012)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    ck=a.out.parent/'resume.pt'
    contract=dict(seed=a.seed,arm=a.arm,steps=STEPS,source=digest(Path(__file__)))
    first=0
    if a.resume:
        old=torch.load(ck,weights_only=True)
        if old['contract']!=contract: raise ValueError('invalid checkpoint contract')
        model.load_state_dict(old['net']);opt.load_state_dict(old['opt']);g.set_state(old['rng']);first=old['step']
    for i in range(first+1,STEPS+1):
        b=torch.randint(len(x),(36,),generator=g)
        chosen,active=model(x[b],ln[b],num[b])
        loss=torch.nn.functional.cross_entropy(chosen,pick[b])
        if a.arm=='provenance':
            loss+=0.45*torch.nn.functional.binary_cross_entropy_with_logits(active,role[b])
        opt.zero_grad();loss.backward();opt.step()
        if i%65==0:save(ck,dict(net=model.state_dict(),opt=opt.state_dict(),rng=g.get_state(),step=i,contract=contract))
    w=a.out.parent/'weights.pt';save(w,model.state_dict())
    atomic(a.out,dict(fit_rows=len(x),weights_sha256=digest(w),parameters=sum(p.numel() for p in model.parameters()),
                      cpu_seconds=time.process_time()-ts,contract=contract))

def evaluate(a):
    rows=data(True)
    x,ln,num,role,pick=encode(rows);result={}
    for arm,seed in product(('plain','provenance'),SEEDS):
        p=a.state/f'v165-raw-{arm}-{seed}'
        w=p/'weights.pt'
        if digest(w)!=read(p/'result.json')['weights_sha256']:raise ValueError('weight hash mismatch')
        net=Model().eval();net.load_state_dict(torch.load(w,weights_only=True))
        with torch.inference_mode():
            y,status=net(x,ln,num)
            pred=y.argmax(1).tolist()
            signs=(status>0).tolist()
        c=Counter();groups={}
        for (doc,t,r,k,g,f,case),q,z in zip(rows,pred,signs,strict=True):
            positions=[int(v) for v in tok(doc) if v.isdigit()]
            def answer(index):return None if not index else 12 if positions[index-1]>=t else 4
            c['pointer_exact']+=q==k;c['answer_exact']+=answer(q)==answer(k)
            c['roles_exact']+=tuple(z)==r
            c['wrong_abstain']+=q==0 and k!=0
            c['wrong_decision']+=q!=0 and k==0
            c['pointer '+f]+=q==k;c['total '+f]+=1
            c['pointer case '+str(case)]+=q==k
            groups[g]=groups.get(g,True) and q==k
        result[f'{arm}-{seed}']=dict(c,groups=len(groups),all_four=sum(groups.values()))
    gain=min(result[f'provenance-{s}']['all_four']-result[f'plain-{s}']['all_four'] for s in SEEDS)
    safe=max(result[f'provenance-{s}']['wrong_decision']-result[f'plain-{s}']['wrong_decision'] for s in SEEDS)<=0
    atomic(a.out,dict(rows=len(rows),result=result,minimum_gain=gain,no_new_wrong_decisions=int(safe),
                      held_sha256=hashlib.sha256(repr(rows).encode()).hexdigest()))

def diagnostic(a):
    r=read(a.state/'v166-raw-held.json')
    summary={k:dict(wrong_answer=v['answer_exact']<r['rows'],wrong_decision=v['wrong_decision'],
                    wrong_abstention=v['wrong_abstain'],
                    hardest=min((v['pointer '+f],f) for f,*_ in HELD)) for k,v in r['result'].items()}
    atomic(a.out,dict(summary=summary,scope='Frozen diagnosis, no additional training or tuning.'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--state',type=Path,required=True)
    p.add_argument('--mode',choices=('fit','eval','diag'),required=True)
    p.add_argument('--arm',choices=('plain','provenance'))
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--threads',type=int,required=True,choices=(1,));p.add_argument('--resume',action='store_true')
    a=p.parse_args();torch.set_num_threads(a.threads)
    {'fit':fit,'eval':evaluate,'diag':diagnostic}[a.mode](a)

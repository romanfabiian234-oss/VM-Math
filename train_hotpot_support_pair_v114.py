"""Natural-context paired support retrieval, not a math solver."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from audit_hotpot_numeric_v113 import packet,tidy,words
from experiment_queue import atomic
from learned_arithmetic_chain import save

K=8
F=10


def pages(root):
    rows={'train':[],'validation':[]}
    for r in json.loads((root/'page-receipt.json').read_bytes()):
        if 'failure'in r: continue
        raw=(root/f"{r['split']}-{r['offset']}.json").read_bytes()
        if sha256(raw).hexdigest()!=r['sha256']:raise ValueError('page checksum mismatch')
        rows[r['split']].extend(x['row'] for x in json.loads(raw)['rows'])
    return rows


def features(row,blocked,questions):
    p=packet(row)
    if not p or len(p[1])!=2 or row['type']!='bridge' or row['answer'].strip().isdigit():
        return None
    doc,gold=p
    title={k:words(k) for k in doc}
    if tidy(row['question']) in questions or any(tidy(d) in blocked for d,_ in gold):
        return None
    q=words(row['question'])
    all_s=[(d,j,words(text)) for d,s in doc.items() for j,text in enumerate(s)]
    def affinity(v):
        d,j,s=v
        return (len(q&s)+.8*len(q&title[d]),len(q&s)/max(1,len(s)))
    candidates=sorted(all_s,key=lambda r:(*affinity(r),r[0],-r[1]),reverse=True)[:K]
    fs=[]; ks=[]
    ground=set(gold)
    for left,right in combinations(candidates,2):
        d,j,s=left; f,k,u=right
        if d==f: continue
        la,lk=affinity(left); ra,rk=affinity(right)
        cross=(s&u)-q
        fs.append([max(la,ra)/10,min(la,ra)/10, max(lk,rk),min(lk,rk),
                   len(q&(s|u))/max(1,len(q)),len(q&s&u)/max(1,len(q)),
                   len(cross)/max(1,len(s|u)),(len(s&title[f])+len(u&title[d]))/10,
                   len((s&u)-title[d]-title[f])/max(1,len(s&u)),min(j,k)/10])
        ks.append({(d,j),(f,k)}==ground)
    if not fs: return ([], -1)
    return fs,ks.index(True) if True in ks else -1


def pack(rows, arm):
    kept=[r for r in rows if r[0]]
    x=np.zeros((len(kept),K*(K-1)//2,F),np.float32)
    mask=np.zeros(x.shape[:2],bool); target=[]
    for i,(fs,y) in enumerate(kept):
        x[i,:len(fs)]=fs; mask[i,:len(fs)]=True;target.append(y)
    if arm=='no-bridge':
        x[:,:,6:9]=0
    return torch.from_numpy(x),torch.from_numpy(mask),torch.tensor(target,dtype=torch.long)


def run(a):
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    t=time.process_time()
    src=pages(a.input)
    va=src['validation']
    outside={tidy(d) for r in va if (p:=packet(r)) is not None for d,_ in p[1]}
    qs={tidy(r['question']) for r in va}
    tr=[f for r in src['train'] if (f:=features(r,outside,qs)) is not None]
    va=[f for r in va if (f:=features(r,set(),set())) is not None]
    x,m,y=pack(tr,a.arm); v,vm,vy=pack(va,a.arm)
    good=y.ge(0)
    if int(good.sum())<50 or len(va)<80:raise ValueError('too little support annotation for pilot')
    net=nn.Sequential(nn.Linear(F,12),nn.Tanh(),nn.Linear(12,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.01)
    a.out.mkdir(parents=True,exist_ok=True)
    ck=a.out/'resume.pt'
    contract=dict(seed=a.seed,arm=a.arm,steps=220,source_sha256=sha256((a.input/'page-receipt.json').read_bytes()).hexdigest(),
       code_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    start=0
    if ck.exists():
        if not a.resume:raise FileExistsError(ck)
        b=torch.load(ck,weights_only=True)
        if b['contract']!=contract:raise ValueError('changed resume contract')
        net.load_state_dict(b['model']);opt.load_state_dict(b['optimizer']);start=b['step']
    x,m,y=x[good],m[good],y[good]
    for step in range(start+1,221):
        gen=torch.Generator().manual_seed(a.seed*100000+step)
        ix=torch.randint(len(y),(32,),generator=gen)
        logits=net(x[ix]).squeeze(-1).masked_fill(~m[ix],-1e9)
        loss=nn.functional.cross_entropy(logits,y[ix])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%55==0:
            save(ck,dict(contract=contract,step=step,model=net.state_dict(),optimizer=opt.state_dict()))
    with torch.inference_mode():
        pred=net(v).squeeze(-1).masked_fill(~vm,-1e9).argmax(-1)
        fixed=(v[:,:,0]+v[:,:,1]).masked_fill(~vm,-1e9).argmax(-1)
    w=a.out/'weights.npz'
    with w.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,**{k:z.detach().numpy() for k,z in net.state_dict().items()})
    w.with_suffix('.tmp').replace(w)
    atomic(a.out/'result.json',dict(contract=contract,train_rows=len(tr),train_shortlist=int(good.sum()),held_questions=len(va),
        held_shortlist=int(vy.ge(0).sum()),held_exact_pair=int(pred.eq(vy).sum()),lexical_fixed_pair=int(fixed.eq(vy).sum()),
        parameters=sum(p.numel() for p in net.parameters()),cpu_seconds=time.process_time()-t,
        weights_sha256=sha256(w.read_bytes()).hexdigest(),
        scope='natural nonnumeric two-document bridge evidence; not mathematical answers'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    p.add_argument('--seed',type=int,required=True,choices=(37,83))
    p.add_argument('--arm',choices=('bridge','no-bridge'),required=True)
    p.add_argument('--resume',action='store_true')
    run(p.parse_args())

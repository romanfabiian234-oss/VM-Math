"""V112: sequence vs bag-preserving scrambled context for quantity grouping."""
import argparse
from collections import Counter,defaultdict
from hashlib import blake2b,sha256
import json
from functools import lru_cache
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiment_queue import atomic
from learned_arithmetic_chain import save
from neural_transfer_story import tokenize

VOCAB=521
WINDOW=13
ASK=32
EMB=12
HIDDEN=12
STEPS=350


@lru_cache(maxsize=8192)
def index(word):
    if word.isdecimal():
        return 1
    return 2+int.from_bytes(blake2b(word.encode(),digest_size=4).digest(),'little')%(VOCAB-2)


def encode(text,arm):
    t,nums,_,q0,_=tokenize(text)
    if not nums or any(p>=q0 for p in nums):
        raise ValueError('expected numerals inside the story only')
    q=t[q0:][:ASK]
    body=t[:q0]
    rows=[]
    for p in nums:
        left=[index(x) for x in body[max(0,p-6):p]]
        right=[index(x) for x in body[p+1:p+7]]
        if arm=='scrambled':
            rng=random.Random('v112/'+str(p)+'/'+' '.join(body))
            rng.shuffle(left)
            rng.shuffle(right)
        rows.append([0]*(6-len(left))+left+[1]+right+[0]*(6-len(right)))
    return rows,[index(x) for x in q]+[0]*(ASK-len(q))


def pack(rows,arm,include_gold=False):
    xs=[encode(r['prompt'],arm) for r in rows]
    n=max(len(x) for x,_ in xs)
    if n>12:
        raise ValueError('candidate budget exceeded')
    x=torch.zeros((len(xs),n,WINDOW),dtype=torch.long)
    m=torch.zeros((len(xs),n),dtype=torch.bool)
    y=torch.zeros_like(m)
    q=torch.tensor([v for _,v in xs],dtype=torch.long)
    for i,(v,_) in enumerate(xs):
        k=len(v)
        x[i,:k]=torch.tensor(v)
        m[i,:k]=True
        if include_gold:
            t,pos,*_=tokenize(rows[i]['prompt'])
            if [int(t[p]) for p in pos]!=rows[i]['values'] or len(rows[i]['eligible'])!=k:
                raise ValueError('gold inventory is not physically aligned')
            y[i,:k]=torch.tensor(rows[i]['eligible'],dtype=torch.bool)
    return x,q,m,y


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.word=nn.Embedding(VOCAB,EMB,padding_idx=0)
        self.local=nn.GRU(EMB,HIDDEN,bidirectional=True,batch_first=True)
        self.query=nn.GRU(EMB,HIDDEN,bidirectional=True,batch_first=True)
        self.head=nn.Sequential(nn.Linear(8*HIDDEN,24),nn.GELU(),nn.Linear(24,1))

    def forward(self,context,query):
        b,n,w=context.shape
        loc,_=self.local(self.word(context.flatten(0,1)))
        loc=loc[:,w//2,:].reshape(b,n,-1)
        z,_=self.query(self.word(query))
        mask=query.ne(0)[...,None]
        q=(z*mask).sum(1)/mask.sum(1).clamp_min(1)
        q=q[:,None,:].expand_as(loc)
        return self.head(torch.cat((loc,q,loc*q,(loc-q).abs()),-1)).squeeze(-1)


def hash_file(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def train(a):
    from vm_context_group_data_v112 import batch
    torch.manual_seed(a.seed)
    model=Model()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    a.out.mkdir(parents=True,exist_ok=True)
    ck=a.out/'resume.pt'
    cfg=dict(seed=a.seed,arm=a.arm,steps=STEPS,batch=24,
             source_sha256=hash_file(Path(__file__).with_name('vm_context_group_data_v112.py')),
             code_sha256=hash_file(__file__))
    start=0
    if ck.exists():
        if not a.resume:
            raise FileExistsError(ck)
        r=torch.load(ck,weights_only=True,map_location='cpu')
        if r['config']!=cfg:
            raise ValueError('changed training contract')
        start=r['step']
        model.load_state_dict(r['model'])
        opt.load_state_dict(r['optimizer'])
    clock,cpu=perf_counter(),process_time()
    for step in range(start+1,STEPS+1):
        rows=batch(a.seed,step,24)
        x,q,m,y=pack(rows,a.arm,True)
        loss=F.binary_cross_entropy_with_logits(model(x,q)[m],y[m].float())
        if not bool(torch.isfinite(loss)):
            raise ValueError('nonfinite loss')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step%50==0:
            save(ck,dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,config=cfg))
    w=a.out/'weights.npz'
    with w.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
    w.with_suffix('.tmp').replace(w)
    atomic(a.out/'fit.json',dict(config=cfg,from_step=start,weights_sha256=hash_file(w),
        checkpoint_sha256=hash_file(ck),parameters=sum(p.numel() for p in model.parameters()),
        cpu_seconds=process_time()-cpu,wall_seconds=perf_counter()-clock,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))


@torch.inference_mode()
def evaluate(a):
    from neural_alias_boundary_v109 import validate
    raw=a.panel.read_bytes()
    if sha256(raw).hexdigest()!=a.seal:
        raise ValueError('fixture hash mismatch')
    rows=json.loads(raw)['items']
    validate(rows)
    out=a.out/'blind.json'
    if out.exists():
        raise FileExistsError(out)
    fit=json.loads((a.out/'fit.json').read_bytes())
    w=a.out/'weights.npz'
    if hash_file(w)!=fit['weights_sha256'] or fit['config']['code_sha256']!=hash_file(__file__) or fit['config']['arm']!=a.arm:
        raise ValueError('candidate identity mismatch')
    model=Model().eval()
    with np.load(w,allow_pickle=False) as f:
        model.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files},strict=True)
    stats=Counter(); pairs=defaultdict(list)
    for r in rows:
        x,q,m,y=pack([r],a.arm,True)
        z=model(x,q)[m]
        t=y[m]
        p=z.ge(0)
        exact=bool(torch.equal(p,t))
        rank=bool(z[t].min()>z[~t].max())
        inds=p.nonzero().flatten().tolist()
        answer=(max if r['intent'] else min)(inds,key=r['values'].__getitem__) if inds else None
        stats.update(rows=1,exact=exact,rank=rank,no_selection=not inds,
                     answer_given_gold_intent=answer==r['answer_index'])
        pairs[r['pair_id']].append((exact,rank))
    for p in pairs.values():
        stats.update(pairs=1,both_exact=all(x[0] for x in p),both_rank=all(x[1] for x in p))
    atomic(out,dict(config=fit['config'],fit_sha256=hash_file(a.out/'fit.json'),
                    fixture_sha256=a.seal,metrics=stats))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,required=True,choices=(37,83))
    p.add_argument('--arm',required=True,choices=('ordered','scrambled'))
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--threads',type=int,required=True,choices=(1,2))
    p.add_argument('--resume',action='store_true')
    p.add_argument('--panel',type=Path)
    p.add_argument('--seal')
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    (train if a.panel is None else evaluate)(a)

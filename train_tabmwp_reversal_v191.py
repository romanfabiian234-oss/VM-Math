"""Matched direct slot heads versus factorized set plus direction."""
import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiment_queue import atomic,read
from tabmwp_reversal_v190 import pack
from train_tabmwp_subtraction_v185 import SLOTS,BUCKETS,encode,ids,terms,save

SEEDS=(307,509)
STEPS=260
LOCAL=8
NCHAR=2

def feats(rows):
    (q,f,c,mask,o),y,v,z=encode(rows)
    toks=torch.zeros(len(rows),SLOTS,NCHAR,LOCAL,dtype=torch.long)
    pos=torch.zeros(len(rows),SLOTS,2)
    for n,row in enumerate(rows):
        qw=terms(row['question'])
        for j,cell in enumerate(row['cells']):
            for dim,label in enumerate(cell[3:5]):
                w=terms(label)
                if not w:continue
                where=[i for i in range(len(qw)-len(w)+1) if qw[i:i+len(w)]==w]
                if len(where)!=1:continue
                at=where[0];pos[n,j,dim]=(at+1)/max(1,len(qw))
                ctx=qw[max(0,at-4):at]+qw[at+len(w):at+len(w)+4]
                h=ids(ctx,LOCAL)
                toks[n,j,dim,:len(h)]=torch.tensor(h)
    return (q,f,c,mask,o,toks,pos),y,v,z

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(BUCKETS,16,padding_idx=0)
        self.rank=nn.Sequential(nn.Linear(119,48),nn.GELU(),nn.Linear(48,2))
    def bag(self,x):return self.emb(x).sum(-2)/x.ne(0).sum(-1).clamp_min(1).unsqueeze(-1)
    def forward(self,q,f,c,mask,o,toks,p):
        g=self.bag(q)[:,None,:].expand(-1,SLOTS,-1)
        l,r=self.bag(f).unbind(2);a,b=self.bag(toks).unbind(2)
        x=torch.cat((g,l,r,g*l,g*r,a,b,c,o,p),-1)
        return self.rank(x).masked_fill(~mask[:,:,None],-torch.inf)

def predict(z,arm):
    idx=torch.arange(len(z))
    if arm=='factor':
        top=z[:,:,0].topk(2,dim=1).indices
        a,b=top[:,0],top[:,1]
        flip=z[idx,b,1]>z[idx,a,1]
        return torch.stack((torch.where(flip,b,a),torch.where(flip,a,b)),1)
    a=z[:,:,0].argmax(1)
    b=z[:,:,1].masked_fill(F.one_hot(a,SLOTS).bool(),-torch.inf).argmax(1)
    return torch.stack((a,b),1)

def lossfn(z,y,arm):
    idx=torch.arange(len(z)); a,b=y.unbind(1)
    if arm=='factor':
        pair=z[:,:,0]
        s=F.log_softmax(pair,dim=1)
        p1=s[idx,a]+F.log_softmax(pair.masked_fill(F.one_hot(a,SLOTS).bool(),-torch.inf),dim=1)[idx,b]
        p2=s[idx,b]+F.log_softmax(pair.masked_fill(F.one_hot(b,SLOTS).bool(),-torch.inf),dim=1)[idx,a]
        set_loss=-torch.logaddexp(p1,p2).mean()
        return .5*set_loss+F.softplus(z[idx,b,1]-z[idx,a,1]).mean()
    right=z[:,:,1].masked_fill(F.one_hot(a,SLOTS).bool(),-torch.inf)
    return (F.cross_entropy(z[:,:,0],a)+F.cross_entropy(right,b))*.5

def digest(path):return sha256(path.read_bytes()).hexdigest()
def train(a, data,sources,seal):
    rows=data['fit']+sources['fit']
    x,y,_,_=feats(rows);n0=len(data['fit'])
    torch.manual_seed(a.seed);g=torch.Generator().manual_seed(a.seed+9120)
    model=Net();optim=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.01)
    cfg=dict(arm=a.arm,seed=a.seed,steps=STEPS,scope=seal['result']['fit'],script=digest(Path(__file__)))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    ck=a.out.with_name('resume.pt');n=0
    if ck.exists():
        old=torch.load(ck,weights_only=True)
        if old['cfg']!=cfg:raise ValueError('changed checkpoint scope')
        model.load_state_dict(old['net']);optim.load_state_dict(old['optim']);g.set_state(old['rng']);n=old['step']
    for step in range(n+1,STEPS+1):
        # Identical batch choices and same 25% observed natural wording per arm.
        k=torch.cat((torch.randint(n0,(36,),generator=g),torch.randint(n0,len(rows),(12,),generator=g)))
        z=model(*(e[k] for e in x));loss=lossfn(z,y[k],a.arm)
        if not torch.isfinite(loss):raise ValueError('nonfinite loss')
        optim.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);optim.step()
        if step%65==0:save(ck,dict(cfg=cfg,step=step,net=model.state_dict(),optim=optim.state_dict(),rng=g.get_state()))
    w=a.out.with_name('weights.pt');save(w,model.state_dict())
    atomic(a.out,dict(cfg=cfg,weights_sha=digest(w),checkpoint_sha=digest(ck),rows=len(rows),
                      parameters=sum(p.numel() for p in model.parameters())))

def score(p,y,v,z,rows):
    ij=(p==y).all(1);pair=(p.sort(1).values==y.sort(1).values).all(1)
    idx=torch.arange(len(p));answer=v[idx,p[:,0]]-v[idx,p[:,1]]==z
    counts=Counter();groups={};families={}
    for r,exact,unord,ans in zip(rows,ij.tolist(),pair.tolist(),answer.tolist(),strict=True):
        counts['ordered']+=exact;counts['set']+=unord;counts['answer']+=ans
        counts['reversed']+=unord and not exact
        counts['answer_collision']+=ans and not exact
        if 'gid' in r:
            g=r['gid'];k=(g,r['family']);q=exact and ans
            groups[g]=groups.get(g,True) and q
            families[k]=families.get(k,True) and q
    return dict(counts,complete_groups=sum(groups.values()),all_groups=len(groups),both_frames=sum(families.values()),all_frames=len(families))

def evaluate(a,data,sources):
    out={}
    tests=[(k,rows,feats(rows)) for k,rows in [('authored',data['held']),('natural',sources['held'])]]
    for arm in ('direct','factor'):
        for seed in SEEDS:
            root=a.out.parent/f'v191-{arm}-{seed}'; w=root/'weights.pt'; proof=read(root/'result.json')
            if digest(w)!=proof['weights_sha'] or proof['cfg']['arm']!=arm or proof['cfg']['seed']!=seed:raise ValueError('frozen checkpoint mismatch')
            net=Net().eval();net.load_state_dict(torch.load(w,weights_only=True))
            with torch.inference_mode():
                out[f'{arm}-{seed}']={k:score(predict(net(*x),arm),y,v,z,rows) for k,rows,(x,y,v,z) in tests}
    gain=[out[f'factor-{s}']['authored']['complete_groups']-out[f'direct-{s}']['authored']['complete_groups'] for s in SEEDS]
    nat=[out[f'factor-{s}']['natural']['answer']-out[f'direct-{s}']['natural']['answer'] for s in SEEDS]
    atomic(a.out,dict(results=out,group_deltas=gain,natural_answer_deltas=nat,advance=min(gain)>=12 and min(nat)>=-5,
                      scope='Table-disjoint original TRAIN, held directions are authored, original-wording held rows remain source-internal.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--admission',type=Path,required=True);p.add_argument('--mode',required=True,choices=('fit','eval'))
    p.add_argument('--arm',choices=('direct','factor'));p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    data,sources,s=pack(a.source)
    if not s['admitted'] or json.loads(json.dumps(s))!=read(a.admission):raise ValueError('scope mismatch')
    if a.mode=='fit':train(a,data,sources,s)
    else:evaluate(a,data,sources)

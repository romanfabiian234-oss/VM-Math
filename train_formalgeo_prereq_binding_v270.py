"""Scratch matched proof-graph diagnostic: gold candidate steps, not proving geometry."""
import argparse,re,json,math
from collections import Counter
from hashlib import sha256
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from audit_formalgeo_proof_source_v266 import records,source,BASE
from audit_formalgeo_matched_schedule_v268 import match,identity,token,points
from audit_formalgeo_reserved_book_hold_v269 import original_chapters
from experiment_queue import atomic

def pool(root,archive):
    ch=original_chapters(archive)
    known={}; data={'GeoQA':{},'ge3-train':{}}
    # Drop cross-source same inputs even where the requested value was changed.
    def struct(r):
        c,t,_=identity(r)
        return c,t
    for r in records(root/'formalgeo7k_v1.tar.gz'):
        s=source(r)
        if s not in ('GeoQA','GeoQA-angle','ge3-train','ge3-validation'):continue
        k=identity(r);known.setdefault(s,set()).add(struct(r))
        if s not in data:continue
        try: p=match(r)
        except ValueError:continue
        h=ch.get(int(BASE.fullmatch(r['source'])[1])) if s=='ge3-train' else None
        data[s][k]=(r['problem_id'],h,p)
    seen=known['GeoQA']|known['GeoQA-angle']|known['ge3-validation']
    train=sorted(data['GeoQA'].values())
    test=sorted(v for k,v in data['ge3-train'].items() if v[1] and k[:2] not in seen)
    assert len(train)>=40 and len(test)>=25
    return train,test
def features(u,v,mode):
    _,_,a=token(u);_,_,b=token(v)
    def pack(x):
        return [len(x)/6,len(points(x))/7,*[k/5 for k in sorted(map(len,x))[:5]],*([0.]*(5-min(5,len(x))))]
    ta,tb=''.join(a),''.join(b)
    shared=points(a)&points(b)
    static=pack(a)+pack(b)+[len(shared)/6,float(len(shared)>0),float(points(b)<=points(a))]
    # Slot features are cross-correspondences, invariant to renaming actual points.
    channels=[]
    for i in range(4):
        for j in range(4):
            x=a[i] if i<len(a) else '';y=b[j] if j<len(b) else ''
            if mode=='binding':
                channels += [len(set(x)&set(y))/4,float(bool(x) and x==y),
                             float(bool(x) and bool(y) and x[0]==y[0]),
                             float(bool(x) and bool(y) and x[-1]==y[-1])]
            else:
                channels += [len(shared)/4,float(points(a)==points(b)),
                            float(len(ta)==len(tb)),float(len(set(ta))==len(set(tb)))]
    return static+channels
def tensors(rows,vocab,mode):
    feats=[];names=[];sides=[];groups=[];books=[]
    for rid,h,p in rows:
        book=h.split('-')[0] if h else 'train'
        for a,b,c in p:
            swap=int(sha256((str(rid)+a+b+c).encode()).hexdigest(),16)%2
            if swap:b,c=c,b
            feats.append([features(a,b,mode),features(a,c,mode)])
            names.append([[vocab.get(token(a)[0],0),vocab.get(token(q)[0],0)] for q in (b,c)])
            sides.append(swap);groups.append(rid);books.append(book)
    return torch.tensor(feats,dtype=torch.float32),torch.tensor(names,dtype=torch.long),torch.tensor(sides),groups,books
class Net(nn.Module):
    def __init__(self,n,d):
        super().__init__()
        self.emb=nn.Embedding(n+1,12,padding_idx=0)
        self.mlp=nn.Sequential(nn.Linear(d+24,48),nn.Tanh(),nn.Linear(48,1))
    def forward(self,x,n):
        return self.mlp(torch.cat((x,self.emb(n).flatten(-2)),dim=-1)).squeeze(-1)
def sha_rows(rows):
    return sha256(repr(rows).encode()).hexdigest()
def execute(a):
    torch.set_num_threads(a.threads)
    train,test=pool(a.source,a.geom_train)
    vocab={k:j+1 for j,k in enumerate(sorted({token(x)[0] for _,_,ps in train for p in ps for x in p}))}
    x,n,y,_,_=tensors(train,vocab,a.mode)
    q,m,w,ids,books=tensors(test,vocab,a.mode)
    assert torch.equal(x[:,0],x[:,1]) if a.mode=='pooled' else bool((x[:,0]!=x[:,1]).any())
    assert torch.equal(n[:,0],n[:,1])
    torch.manual_seed(a.seed)
    model=Net(len(vocab),x.shape[-1])
    initial=sha256(b''.join(v.detach().contiguous().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    opt=torch.optim.AdamW(model.parameters(),lr=0.002)
    a.weights.parent.mkdir(parents=True,exist_ok=True)
    g=torch.Generator().manual_seed(a.seed+600)
    for _ in range(180):
        i=torch.randint(len(x),(32,),generator=g)
        opt.zero_grad(set_to_none=True);loss=F.cross_entropy(model(x[i],n[i]),y[i]);loss.backward();opt.step()
    with torch.no_grad():
        z=model(q,m); gaps=z[torch.arange(len(w)),w]-z[torch.arange(len(w)),1-w]
        gaps=gaps.tolist()
        # Tie is not called correct. Expected pair score 0.5 for random tiebreaking.
        correct=Counter();ties=Counter();count=Counter();root_result={}
        for g,r,b in zip(gaps,ids,books):
            count[b]+=1;correct[b]+=int(g>1e-7);ties[b]+=int(abs(g)<=1e-7)
            root_result[r]=root_result.get(r,True) and g>1e-7
        report=dict(mode=a.mode,seed=a.seed,initial_sha=initial,parameters=sum(p.numel() for p in model.parameters()),
          fit_roots=len(train),fit_pairs=len(x),held_roots=len(test),held_pairs=len(q),held_per_book=dict(count),
          held_pairs_correct=dict(correct),held_pairs_tied=dict(ties),held_all_pairs_correct=sum(root_result.values()),
          log_loss=float(F.cross_entropy(z,w)),
          matched_source_and_candidate_hashes=[sha_rows(train),sha_rows(test)])
    torch.save(model.state_dict(),a.weights)
    report['weights_sha']=sha256(a.weights.read_bytes()).hexdigest()
    atomic(a.out,report)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','geom_train','out','weights'):p.add_argument('--'+k.replace('_','-'),type=Path,required=True)
    p.add_argument('--mode',choices=('binding','pooled'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args()
    assert features('a(1,AB,CD)','b(1,AX,CY)','binding')==features('a(1,FG,HI)','b(1,FJ,HK)','binding')
    assert len(features('a(1,AB,CD)','b(1,CY,AB)','binding'))==len(features('a(1,AB,CD)','b(1,CY,AB)','pooled'))
    execute(a)

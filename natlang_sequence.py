"""Tiny sequence models for signed fact extraction, trained only on generated syntax."""
import argparse
from collections import Counter
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn

from natlang_atoms import ATTRIBUTES,STOP,candidates,panel,tokens
from natlang_fact_model import fixtures
from train import atomic_npz

LIMIT=48


def symbolic(text,pair):
    name,pred=pair
    out=[]
    for item in tokens(text):
        w=item.lower()
        if w==name:
            out.append('@entity')
        elif w==pred:
            out.append('@attr')
        elif w in ATTRIBUTES:
            out.append('@other-attr')
        elif item[:1].isupper() and w not in STOP:
            out.append('@other-entity')
        else:
            out.append(w)
    if len(out)>LIMIT:
        return None
    return out


def encode(rows,vocab=None):
    data=[]
    labels=[]
    choices=[]
    for text,g in rows:
        opts=[]
        for n,p in candidates(text):
            seq=symbolic(text,(n,p))
            if seq is None:
                continue
            opts.append((n,p))
            data.append(seq)
            labels.append(1 if (n,p,True) in g else 2 if (n,p,False) in g else 0)
        choices.append(tuple(opts))
    if vocab is None:
        vocab={key:i+2 for i,key in enumerate(sorted({x for line in data for x in line}))}
    X=np.zeros((len(data),LIMIT),np.int64)
    for i,line in enumerate(data):
        X[i,:len(line)]=[vocab.get(x,1) for x in line]
    return torch.from_numpy(X),torch.tensor(labels,dtype=torch.long),choices,vocab


class Sequence(nn.Module):
    def __init__(self,vocab,mode):
        super().__init__()
        self.mode=mode
        self.embed=nn.Embedding(vocab,14,padding_idx=0)
        if mode=='conv':
            self.branch=nn.Sequential(nn.Conv1d(14,20,3,padding=1),nn.Tanh(),
                                      nn.Conv1d(20,16,3,padding=1),nn.Tanh())
            n=16
        else:
            self.branch=nn.GRU(14,10,batch_first=True,bidirectional=True)
            n=20
        self.top=nn.Linear(2*n,3)

    def forward(self,t):
        emb=self.embed(t)
        mask=(t!=0).unsqueeze(-1)
        if self.mode=='conv':
            z=self.branch(emb.transpose(1,2)).transpose(1,2)
        else:
            z,_=self.branch(emb)
        largest=z.masked_fill(~mask,-1e4).amax(1)
        average=(z*mask).sum(1)/mask.sum(1).clamp_min(1)
        return self.top(torch.cat((largest,average),1))


def fit(X,y,mode,size,seed):
    torch.manual_seed(seed)
    net=Sequence(size,mode)
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.01)
    class_count=torch.bincount(y,minlength=3)
    w=(class_count.max()/class_count.clamp_min(1)).sqrt()
    loss=nn.CrossEntropyLoss(weight=w)
    begin=perf_counter()
    for j in range(12):
        for batch in torch.randperm(len(X)).split(128):
            opt.zero_grad(set_to_none=True)
            error=loss(net(X[batch]),y[batch])
            error.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
    return net.eval(),perf_counter()-begin


def assess(net,rows,encoded):
    X,y,choices,_=encoded
    with torch.no_grad():
        prob=torch.cat([net(t).softmax(1) for t in X.split(256)]).numpy()
    cls=prob.argmax(1)
    res={}
    for cutoff in (0,.8,.95):
        d=Counter(sentences=len(rows),correct_atoms=0,false_atoms=0,exact_sentences=0,gold_atoms=0)
        k=0
        for (_,expected),c in zip(rows,choices):
            seen=set()
            for n,p in c:
                one=cls[k]
                if one and prob[k,one]>=cutoff:
                    seen.add((n,p,one==1))
                k+=1
            d['correct_atoms']+=len(seen&expected)
            d['false_atoms']+=len(seen-expected)
            d['gold_atoms']+=len(expected)
            d['exact_sentences']+=seen==expected
        res[str(cutoff)]=dict(d)
    return res


def run(source,out,weights):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    before,cpu=perf_counter(),process_time()
    train=list(fixtures(8171412,960,'train'))
    X,y,_,vocab=encode(train)
    panels={'near':list(fixtures(318136,240,'near')),'far':list(fixtures(812699,240,'far')),
            'external':list(panel(source))}
    cmds={k:encode(rows,vocab) for k,rows in panels.items()}
    rs={}
    archive={'vocab':np.array(json.dumps(vocab,sort_keys=True))}
    for mode in ('conv','gru'):
        for seed in (7,23,47):
            key=f'{mode}_{seed}'
            net,secs=fit(X,y,mode,len(vocab)+2,seed)
            for name,w in net.state_dict().items():
                archive[f'{key}:{name}']=w.detach().numpy().copy()
            rs[key]=dict(train_wall_s=secs,parameters=sum(x.numel() for x in net.parameters()),
                         panels={k:assess(net,v,cmds[k]) for k,v in panels.items()})
    atomic_npz(weights,archive)
    out.write_text(json.dumps(dict(results=rs,epochs=12,cpu_s=process_time()-cpu,
                      wall_s=perf_counter()-before,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
                      indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    a=p.parse_args()
    run(a.source,a.out,a.weights)

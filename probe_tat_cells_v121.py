"""Test learned row/column-language binding before trying to predict programs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import torch
from torch import nn

from experiment_queue import atomic
from learned_arithmetic_chain import save
from audit_tat_evidence_v120 import PIN,assess,canon,evidence,replay,table_tag

MAX=128
BUDGET=4
WORD=re.compile(r"[a-z]+|[0-9]+")
STOP=set("whats what which between and the or to a in of was is for are as on with from calculate how were much many".split())

def terms(s):return set(WORD.findall(canon(s)))-STOP

def examples(bundles,train=None):
    blocked,ids,qs=(set(),set(),set()) if train is None else train
    result=[];seen=set()
    for r in bundles:
        key=table_tag(r)
        if key in blocked or r['table']['uid'] in ids:continue
        tab=r['table']['table']; f=evidence(r)
        cells=sorted(p[1:] for locs in f.values() for p in locs if p[0]=='table')
        if not BUDGET<len(cells)<=MAX:continue
        coords={(i,j):ix for ix,(i,j) in enumerate(cells)}
        contexts=[]
        for i,j in cells:
            row=terms(' '.join(tab[i][:1]))
            col=terms(' '.join(line[j] for line in tab[:min(2,i)] if j<len(line)))
            value=tab[i][j]
            contexts.append((row,col,(i/max(1,len(tab)),j/max(1,len(tab[i])),
                                      len(value)/13,int(value.rstrip().endswith('%')))))
        for q in r['questions']:
            name=canon(q['question'])
            if (q['answer_type']!='arithmetic' or q['answer_from']!='table'
                or name in qs or (key,name) in seen):continue
            try:
                _,n=assess(q,f)
                if n not in (2,3,4):continue
                _,refs,_=replay(q['derivation'])
            except (ValueError,TypeError,SyntaxError,ZeroDivisionError):continue
            roles={coords[p[1:]] for v in refs for p in f[v] if p[0]=='table'}
            if len(roles)>BUDGET:continue
            asked=terms(q['question'])
            feat=[]
            for row,col,base in contexts:
                both=row|col
                overlap=lambda x:len(asked&x)/max(1,len(x))
                feat.append([*base,overlap(both),len(asked&both)/max(1,len(asked)),overlap(row),overlap(col),
                             int(bool(asked&row) and bool(asked&col))])
            result.append((feat,roles,key))
            seen.add((key,name))
    return result

def pack(items,arm):
    x=torch.zeros(len(items),MAX,9);m=torch.zeros(len(items),MAX,dtype=torch.bool);y=torch.zeros_like(m)
    for i,(a,b,_) in enumerate(items):
        x[i,:len(a)]=torch.tensor(a);m[i,:len(a)]=True;y[i,list(b)]=True
    if arm=='untyped':x[:,:,6:]=0
    return x,m,y

def run(a):
    t=time.process_time();torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    rows={}
    for split,digest in PIN.items():
        raw=(a.data/f'{split}.json').read_bytes()
        if sha256(raw).hexdigest()!=digest:raise ValueError('source changed')
        rows[split]=json.loads(raw,parse_float=str)
    source=rows['train']
    train=examples(source)
    test=examples(rows['dev'],({table_tag(r) for r in source},{r['table']['uid'] for r in source},
                               {canon(q['question']) for r in source for q in r['questions']}))
    a.out.mkdir(parents=True,exist_ok=True)
    result=dict(fitted=False,train=len(train),held=len(test),held_tables=len({c for _,_,c in test}))
    if len(train)>=150 and len(test)>=25:
        x,m,y=pack(train,a.arm); xx,mm,yy=pack(test,a.arm)
        net=nn.Sequential(nn.Linear(9,12),nn.Tanh(),nn.Linear(12,1))
        opt=torch.optim.AdamW(net.parameters(),lr=.009)
        contract=dict(arm=a.arm,seed=a.seed,steps=260,code=sha256(Path(__file__).read_bytes()).hexdigest())
        ck=a.out/'resume.pt';done=0
        if ck.exists():
            if not a.resume:raise FileExistsError(ck)
            old=torch.load(ck,weights_only=True)
            if old['contract']!=contract:raise ValueError('changed checkpoint contract')
            net.load_state_dict(old['net']);opt.load_state_dict(old['opt']);done=old['step']
        for step in range(done+1,261):
            ix=torch.randint(len(x),(24,),generator=torch.Generator().manual_seed(a.seed*10000+step))
            z=net(x[ix]).squeeze(-1)[m[ix]];target=y[ix][m[ix]]
            loss=nn.functional.binary_cross_entropy_with_logits(z,target.float(),pos_weight=torch.tensor(3.))
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if step%65==0:save(ck,dict(contract=contract,step=step,net=net.state_dict(),opt=opt.state_dict()))
        with torch.inference_mode():
            def hit(values):
                positions=values.masked_fill(~mm,-1e9).argsort(descending=True,stable=True)[:,:BUDGET]
                retained=yy.gather(1,positions).sum(1)
                return dict(exact=int(retained.eq(yy.sum(1)).sum()),retained=int(retained.sum()))
            result.update(fitted=True,learned=hit(net(xx).squeeze(-1)),lexical=hit(xx[:,:,4]+xx[:,:,5]),
                          total_operands=int(yy.sum()),parameters=sum(p.numel() for p in net.parameters()))
        w=a.out/'weights.pt';save(w,net.state_dict());result['weights_sha256']=sha256(w.read_bytes()).hexdigest()
    atomic(a.out/'result.json',dict(result,source_sha256=PIN,seed=a.seed,arm=a.arm,
                                   scope='only table-supported multi-op questions, all needed cells in top4',
                                   cpu_seconds=time.process_time()-t))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arm',choices=('typed','untyped'),required=True);p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);p.add_argument('--resume',action='store_true')
    run(p.parse_args())

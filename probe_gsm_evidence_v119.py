"""Test whether language cues preserve every needed source numeral in natural math."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import time
from collections import Counter

import torch
from torch import nn

from audit_grounded_dag_scope_v79 import read,norm,TEST,TEST_SHA256
from experiment_queue import atomic
from learned_arithmetic_chain import save
from vm_gsm8k_grounded_dag_v79 import screen,SOURCE_PATH,SOURCE_SHA256

WORD=re.compile(r"[a-z]+")
BREAK=re.compile(r"(?<=[.!?])\s+")
STOP=set("the a an and of to in at on for by from it is are was were would do did does he she they his her their how much many".split())
CUES=[set(g.split()) for g in ("each per every apiece", "total altogether combined sum together",
    "left remain remaining lost sold gave spent fewer less", "another more extra additional added",
    "first then next after before later finally", "original originally initial started beginning",
    "cost price dollar dollars pay cents", "not except unused extra only")]

def evidence_features(row):
    text=row["prompt"].lower()
    cuts=[0]+[m.end() for m in BREAK.finditer(text)]+[len(text)]
    question=next((text[a:b] for a,b in reversed(list(zip(cuts,cuts[1:]))) if '?' in text[a:b]),text[cuts[-2]:])
    q=set(WORD.findall(question))-STOP
    values=[]
    for left,right in row['numeric_char_spans']:
        i=next(i for i,b in enumerate(cuts[1:]) if right<=b)
        a,b=cuts[i:i+2]
        sent=set(WORD.findall(text[a:b]))-STOP
        window=text[max(a,left-45):left]+' '+text[right:min(right+45,b)]
        local=set(WORD.findall(window))-STOP
        values.append([left/max(1,len(text)),i/max(1,len(cuts)-2),
                       len(q&sent)/max(1,len(q)),len(q&local)/max(1,len(q)),
                       len(sent)/35,int('?' in text[a:b]), (right-left)/6,
                       *[int(bool(local & cues)) for cues in CUES]])
    return values

def candidate(rows, blocked):
    out=[];reject=Counter();seen=set(blocked)
    for i,x in enumerate(rows):
        k=norm(x['question'],True)
        if k in seen:
            reject['prior_digit_masked_question']+=1;continue
        why,y=screen(x,i)
        if why:
            reject[why]+=1;continue
        used=set(y['provenance']['used_raw'])
        size=len(y['numeric_char_spans'])
        if size<=4 or not 2<=len(used)<=4:
            reject['not_informative_top4']+=1;continue
        out.append((evidence_features(y),used,y['id']))
        seen.add(k)
    return out,reject

def pack(data,arm):
    f=torch.zeros(len(data),8,15)
    mask=torch.zeros(len(data),8,dtype=torch.bool)
    y=torch.zeros_like(mask)
    for i,(features,indices,_) in enumerate(data):
        n=len(features);f[i,:n]=torch.tensor(features);mask[i,:n]=True;y[i,list(indices)]=True
    if arm=='control':
        f[:,:,7:]=0
    return f,mask,y

def run(a):
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    t=time.process_time()
    tr=read(SOURCE_PATH,SOURCE_SHA256,7473)
    train,tr_bad=candidate(tr,set())
    held,held_bad=candidate(read(TEST,TEST_SHA256,1319),{norm(x['question'],True) for x in tr})
    a.out.mkdir(parents=True,exist_ok=True)
    result=dict(train=len(train),held=len(held),train_rejections=tr_bad,held_rejections=held_bad,
                fit=False,source_train=SOURCE_SHA256,source_test=TEST_SHA256)
    if len(train)>=60 and len(held)>=20:
        x,m,y=pack(train,a.arm);ex,em,ey=pack(held,a.arm)
        net=nn.Sequential(nn.Linear(15,16),nn.Tanh(),nn.Linear(16,1))
        opt=torch.optim.AdamW(net.parameters(),lr=.008)
        ck=a.out/'resume.pt'
        contract=dict(code=sha256(Path(__file__).read_bytes()).hexdigest(),arm=a.arm,seed=a.seed,steps=240)
        start=0
        if ck.exists():
            if not a.resume:raise FileExistsError(ck)
            saved=torch.load(ck,weights_only=True)
            if saved['contract']!=contract:raise ValueError('different resume contract')
            net.load_state_dict(saved['net']);opt.load_state_dict(saved['opt']);start=saved['step']
        for step in range(start+1,241):
            ix=torch.randint(len(x),(32,),generator=torch.Generator().manual_seed(a.seed*10000+step))
            z=net(x[ix]).squeeze(-1);ym=y[ix];mask=m[ix]
            loss=nn.functional.binary_cross_entropy_with_logits(z[mask],ym[mask].float())
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if step%60==0:
                save(ck,dict(contract=contract,step=step,net=net.state_dict(),opt=opt.state_dict()))
        with torch.inference_mode():
            pred=net(ex).squeeze(-1).masked_fill(~em,-1e9)
            picks=pred.topk(4).indices
            hit=ey.gather(1,picks).sum(1)
            lex=ex[:,:,2].masked_fill(~em,-1e9).argsort(dim=1,descending=True,stable=True)[:,:4]
            lexical=ey.gather(1,lex).sum(1)
        w=a.out/'weights.pt';save(w,net.state_dict())
        result.update(fit=True,exact=int((hit==ey.sum(1)).sum()),lexical=int((lexical==ey.sum(1)).sum()),
                      operands=int(hit.sum()),target_operands=int(ey.sum()),scope='coverage, not end-to-end',
                      parameters=sum(p.numel() for p in net.parameters()),weights_sha256=sha256(w.read_bytes()).hexdigest())
    atomic(a.out/'result.json',dict(result,arm=a.arm,seed=a.seed,cpu_seconds=time.process_time()-t))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--arm',choices=('cues','control'),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    p.add_argument('--resume',action='store_true')
    run(p.parse_args())

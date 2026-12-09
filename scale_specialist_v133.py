"""Train an output-scale head on source-valid expressions without showing answers."""
import argparse,gzip,hashlib,json,re,time
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import torch
from torch import nn
from experiment_queue import atomic
from learned_arithmetic_chain import save
from audit_tat_evidence_v120 import PIN,canon,replay,table_tag
from screen_finqa_text_roles import HASH
from audit_finqa_transfer_v130 import parse,tablesig

WIDTH=146
HINTS=['percentage','percent','proportion','portion','ratio','fraction','change','increase',
       'decrease','growth','margin','difference','average','total','share','times','rate','point']
def encode(q):
    q=canon(q);w=re.findall(r'[a-z]+',q)
    y=torch.zeros(WIDTH)
    for x in w:y[int(hashlib.sha256(x.encode()).hexdigest()[:6],16)%128]=1.
    for i,x in enumerate(HINTS):y[128+i]=float(any(t.startswith(x) for t in w))
    return y

def labels(raw):
    x=[]
    for bundle in raw:
        key=table_tag(bundle)
        for q in bundle['questions']:
            if q['answer_type']!='arithmetic' or q['answer_from']!='table':continue
            try:
                v,_,_=replay(q['derivation']); ans=F(str(q['answer']))
                choices=[i for i,k in enumerate((1,100)) if abs(v*k-ans)<=F(1,200)]
                if len(choices)!=1 or (choices[0] and q['scale']!='percent'):continue
            except (ValueError,SyntaxError,TypeError,ZeroDivisionError):continue
            x.append((canon(q['question']),choices[0],key))
    return x

def load(a):
    result={}
    for n in ('train','dev'):
        raw=(a.source/(n+'.json')).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=PIN[n]:raise ValueError('wrong TAT-QA file')
        result[n]=json.loads(raw,parse_float=str)
    train=labels(result['train']);ques={r[0] for r in train};keys={table_tag(r) for r in result['train']}
    held=[r for r in labels(result['dev']) if r[0] not in ques and r[2] not in keys]
    return train,held,result['train']

def counts(rows):
    c=Counter(x[1] for x in rows);return {'direct':c[0],'percent':c[1]}
def features(rows):
    return torch.stack([encode(x[0]) for x in rows]),torch.tensor([x[1] for x in rows],dtype=torch.float)
def build():
    return nn.Sequential(nn.Linear(WIDTH,12),nn.Tanh(),nn.Linear(12,1))
def metrics(pred,y):
    pred=pred.bool();y=y.bool()
    return dict(direct=int((~pred&~y).sum()),percent=int((pred&y).sum()),
                total_direct=int((~y).sum()),total_percent=int(y.sum()),
                balanced_accuracy=(float((~pred&~y).sum()/max(1,int((~y).sum())))+
                    float((pred&y).sum()/max(1,int(y.sum()))))/2)
def report(model,rows):
    x,y=features(rows)
    with torch.inference_mode():return metrics(model(x).squeeze(-1)>0,y)

def finqa(a,prior):
    b=gzip.open(a.finqa,'rb').read()
    if hashlib.sha256(b).hexdigest()!=HASH['dev']:raise ValueError('use exactly FinQA DEV, not the quarantined TEST')
    sig={tablesig(z['table']['table']) for z in prior}
    ques={canon(q['question']) for z in prior for q in z['questions']}
    r=[];seen=set()
    for item in json.loads(b,parse_float=str):
        q=item['qa']; text=canon(q['question']);key=tablesig(item['table'])
        if text in ques or key in sig or (key,text) in seen:continue
        if not q['gold_inds'] or not all(str(k).startswith('table_') for k in q['gold_inds']):continue
        try:
            value,_,_=replay(parse(q['program']))
            if abs(value-F(str(q['exe_ans']).replace(',','')))>F(1,200):continue
        except (ValueError,SyntaxError,TypeError,ZeroDivisionError):continue
        seen.add((key,text));r.append((text,0,key))
    return r

def run(a):
    t=time.process_time();torch.set_num_threads(a.threads);torch.manual_seed(37)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    fit,held,prior=load(a)
    out=dict(train=counts(fit),held=counts(held),mode=a.mode,source_hash=PIN)
    ready=min(out['train'].values())>=30 and min(out['held'].values())>=15
    out['pass_scope']=int(ready)
    if a.mode=='scope':
        atomic(a.out,out);return
    if not ready:raise ValueError('class support gate not met')
    if a.mode in ('fit-balanced','fit-ordinary'):
        net=build(); x,y=features(fit)
        opt=torch.optim.AdamW(net.parameters(),lr=.003)
        pos=out['train']['direct']/out['train']['percent'] if a.mode=='fit-balanced' else 1.
        w=torch.tensor(pos,dtype=torch.float)
        a.out.parent.mkdir(parents=True,exist_ok=True);ck=a.out.parent/'resume.pt'
        key=dict(mode=a.mode,steps=360,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        start=0
        if ck.exists():
            if not a.resume:raise FileExistsError(ck)
            z=torch.load(ck,weights_only=True)
            if z['key']!=key:raise ValueError('incompatible checkpoint')
            net.load_state_dict(z['net']);opt.load_state_dict(z['opt']);start=z['step']
        for i in range(start+1,361):
            ix=torch.randint(len(y),(64,),generator=torch.Generator().manual_seed(370000+i))
            loss=nn.functional.binary_cross_entropy_with_logits(net(x[ix]).squeeze(-1),y[ix],pos_weight=w)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if i%90==0:save(ck,dict(key=key,net=net.state_dict(),opt=opt.state_dict(),step=i))
        wt=a.out.parent/'weights.pt';save(wt,net.state_dict())
        out.update(weights_sha256=hashlib.sha256(wt.read_bytes()).hexdigest(),metrics=report(net.eval(),held),
                   parameters=sum(p.numel() for p in net.parameters()))
    else:
        ext=finqa(a,prior)
        if len(ext)<20:raise ValueError('too little different-corpus DEV data')
        scores={}
        for mode in ('fit-ordinary','fit-balanced'):
            p=a.state/f'v134-scale-{mode}'
            rec=json.loads((p/'result.json').read_text())
            w=p/'weights.pt'
            if hashlib.sha256(w.read_bytes()).hexdigest()!=rec['weights_sha256']:raise ValueError('wrong weights')
            net=build().eval();net.load_state_dict(torch.load(w,weights_only=True))
            scores[mode]=dict(tat=report(net,held),finqa_dev=report(net,ext))
        out.update(test_rows=len(ext),results=scores,scope='FinQA DEV direct only, no FinQA TEST or full solver score')
    atomic(a.out,dict(out,cpu_seconds=time.process_time()-t))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('out','source','state','finqa'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--mode',choices=('scope','fit-ordinary','fit-balanced','evaluate'),required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);p.add_argument('--resume',action='store_true')
    run(p.parse_args())

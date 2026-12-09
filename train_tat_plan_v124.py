"""Fresh table-disjoint diagnostic: rank cells and predict a two-op plan."""
from argparse import ArgumentParser
import ast,json,time,re
from hashlib import sha256
from pathlib import Path
from fractions import Fraction
from collections import Counter
import torch
from torch import nn

from audit_tat_evidence_v120 import PIN,assess,canon,table_tag,evidence,replay,OPS,GROUP
from experiment_queue import atomic
from learned_arithmetic_chain import save
from probe_tat_cells_v121 import terms
MAX=128
OPS_T=tuple(OPS)
FEAT=9
Q=160

def program(s):
    clean=GROUP.sub('',s).replace('[','(').replace(']',')').strip()
    t=ast.parse(clean,mode='eval').body
    side=int(isinstance(t.right,ast.BinOp))
    nested=t.right if side else t.left
    endpoint=t.left if side else t.right
    atoms=[nested.left,nested.right,endpoint]
    return [OPS_T.index(type(nested.op)),OPS_T.index(type(t.op)),side], [
        Fraction(ast.get_source_segment(clean,a)) for a in atoms]

def pack(rows, blocked=()):
    qs=set(blocked);seen=set();out=[]
    for r in rows:
        key=table_tag(r)
        t=r['table']['table']; found=evidence(r)
        physical=sorted((v,p[1:]) for v,loc in found.items() for p in loc if p[0]=='table')
        physical.sort(key=lambda x:x[1])
        if not 5<=len(physical)<=MAX:continue
        positions={p:i for i,(_,p) in enumerate(physical)}
        val_to_coords={v:[z[1:] for z in ps if z[0]=='table'] for v,ps in found.items()}
        contexts=[(terms(' '.join(t[i][:1])),terms(' '.join(row[j] for row in t[:min(i,2)] if j<len(row))),i,j)
                  for _,(i,j) in physical]
        for a in r['questions']:
            name=canon(a['question'])
            if (a['answer_type']!='arithmetic' or a['answer_from']!='table'
                or name in qs or (key,name) in seen):continue
            try:
                _,n=assess(a,found)
                if n!=2:continue
                shape,refs=program(a['derivation'])
                evaluated,_,_=replay(a['derivation'])
                target=Fraction(str(a['answer']))
                valid=[i for i,f in enumerate((1,100)) if abs(f*evaluated-target)<=Fraction(1,200)]
                if a['scale']=='percent' and len(valid)!=1:continue
                shape.append(valid[0] if a['scale']=='percent' else 0)
            except (ValueError,SyntaxError,ZeroDivisionError):continue
            loc=[positions[val_to_coords[v][0]] for v in refs]
            words=terms(name)
            q=torch.zeros(Q)
            for w in words:
                if not w.isdigit():
                    q[int(sha256(w.encode()).hexdigest()[:6],16)%Q]=1.
            x=torch.zeros(MAX,FEAT);mask=torch.zeros(MAX,dtype=torch.bool);y=torch.zeros(MAX)
            for i,(rt,ct,j,k) in enumerate(contexts):
                rb=len(words&rt)/max(1,len(rt));cb=len(words&ct)/max(1,len(ct))
                ub=len(words&(rt|ct))/max(1,len(rt|ct))
                x[i]=torch.tensor([j/max(1,len(t)),k/max(1,len(t[j])),ub,rb,cb,
                    float(rb>0 and cb>0),len(words&(rt|ct))/max(1,len(words)),
                    len(rt)/12,len(ct)/12])
                mask[i]=True
            y[loc]=1
            out.append((q,x,mask,y,shape,loc,[v for v,_ in physical],Fraction(str(a['answer'])),key))
            seen.add((key,name))
    return out

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.rank=nn.Sequential(nn.Linear(FEAT,16),nn.Tanh(),nn.Linear(16,1))
        self.query=nn.Sequential(nn.Linear(Q+4*FEAT,48),nn.Tanh(),nn.Linear(48,24))
    def forward(self,q,x,keep):
        h=self.query(torch.cat((q,x.gather(1,keep[:,:,None].expand(-1,-1,FEAT)).flatten(1)),1))
        return (h[:,:4],h[:,4:8],h[:,8:10],h[:,10:12],h[:,12:16],h[:,16:20],h[:,20:24])

def tops(z,mask):
    return z.masked_fill(~mask,-1.e9).argsort(descending=True,stable=True)[:,:4].sort(dim=1).values

def data(rows):
    return tuple(torch.stack([r[i] for r in rows]) for i in range(4))

def scored(model,rows):
    q,x,m,y=data(rows)
    lex=x[:,:,2]+x[:,:,6]
    arms=dict(learned=tops(model.rank(x).squeeze(-1),m),lexical=tops(lex,m),
              oracle=tops(lex+10*y,m))
    out={}
    for arm,k in arms.items():
        z=list(zip(*[t.argmax(1).tolist() for t in model(q,x,k)]))
        metrics=Counter()
        for i,t in enumerate(z):
            r=rows[i]; s=list(t[:4]); idx=[int(k[i,j]) for j in t[4:]]
            metrics['all_operands']+=int(set(r[5])<=set(k[i].tolist()))
            metrics['structure']+=int(s[:3]==r[4][:3])
            metrics['scale']+=int(s[3]==r[4][3])
            metrics['strict_plan']+=int(s==r[4] and idx==r[5])
            values=[r[6][j] for j in idx]
            inner,outer=[OPS[OPS_T[j]] for j in s[:2]]
            try:
                n=inner(*values[:2]);answer=outer(values[2],n) if s[2] else outer(n,values[2])
            except ZeroDivisionError: continue
            metrics['answer']+=int(abs(answer*(100 if s[3] else 1)-r[7])<=Fraction(1,200))
        out[arm]=dict(metrics)
    return out

def run(a):
    t=time.process_time();torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    raw=a.train.read_bytes()
    if sha256(raw).hexdigest()!=PIN['train']:raise ValueError('changed corpus')
    rs=json.loads(raw,parse_float=str)
    fit=[r for r in rs if int(table_tag(r)[:8],16)%3!=a.fold]
    hold=[r for r in rs if int(table_tag(r)[:8],16)%3==a.fold]
    ids={r['table']['uid'] for r in fit}
    fit_data=pack(fit);holds=pack([r for r in hold if r['table']['uid'] not in ids],
                                  [canon(q['question']) for r in fit for q in r['questions']])
    if len(fit_data)<100 or len(holds)<60:raise ValueError('too little data after explicit scale two-op filter')
    q,x,m,y=data(fit_data); z=torch.tensor([r[4]+r[5] for r in fit_data])
    net=Model(); opt=torch.optim.AdamW(net.parameters(),lr=.005)
    a.out.mkdir(parents=True,exist_ok=True);ck=a.out/'resume.pt'
    contract=dict(seed=a.seed,fold=a.fold,steps=320,code=sha256(Path(__file__).read_bytes()).hexdigest())
    start=0
    if ck.exists():
        if not a.resume:raise FileExistsError(ck)
        past=torch.load(ck,weights_only=True)
        if past['contract']!=contract:raise ValueError('different resume contract')
        net.load_state_dict(past['net']);opt.load_state_dict(past['opt']);start=past['step']
    for step in range(start+1,321):
        ix=torch.randint(len(q),(24,),generator=torch.Generator().manual_seed(a.seed*100000+step))
        ti=x[ix];mask=m[ix];gold=y[ix]; labels=z[ix].clone()
        keep=tops(ti[:,:,2]+ti[:,:,6]+10*gold,mask)
        labels[:,4:]=(labels[:,4:,None]==keep[:,None,:]).long().argmax(-1)
        out=net(q[ix],ti,keep)
        loss=nn.functional.binary_cross_entropy_with_logits(net.rank(ti).squeeze(-1)[mask],gold[mask],
                     pos_weight=torch.tensor(4.))
        loss=loss+sum(nn.functional.cross_entropy(value,labels[:,i]) for i,value in enumerate(out))
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%80==0:save(ck,dict(contract=contract,step=step,net=net.state_dict(),opt=opt.state_dict()))
    with torch.inference_mode():metrics=scored(net.eval(),holds)
    w=a.out/'weights.pt';save(w,net.state_dict())
    atomic(a.out/'result.json',dict(fit=len(fit_data),held=len(holds),held_tables=len({r[-1] for r in holds}),
           results=metrics,contract=contract,train_sha256=PIN['train'], weights_sha256=sha256(w.read_bytes()).hexdigest(),
           scope='new weights; group-disjoint internal benchmark; exact arithmetic interpreter evaluates opt-in neural plan',
           parameters=sum(p.numel() for p in net.parameters()),cpu_seconds=time.process_time()-t))

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--train',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fold',type=int,choices=(0,1,2),required=True);p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);p.add_argument('--resume',action='store_true')
    run(p.parse_args())

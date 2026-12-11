"""Factorial structural diagnostic: exact bounds from text vs direct label prediction."""
import argparse,collections,random,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from research_scope_counterfactual_fit_v459 import STYLES,DOMAINS,words,pure_num,gettok,report
from research_gsm_role_margin_v416 import atomic_json,journal

def panel(n,seed,forms,domains,lo,hi):
    r=random.Random(seed);seen=set();data=[]
    while len(seen)<n:
        num_low,num_high=sorted(r.sample(range(lo,hi+1),2))
        style=r.choice(forms);noun=r.choice(domains)
        choice=(num_low,num_high,style,noun)
        if choice in seen:continue
        seen.add(choice)
        f,*qs=STYLES[style]
        for a,b in ((num_low,num_high),(num_low,num_low),(num_high,num_low)):
            base=f.format(lo=a,hi=b,n=noun)
            # Stable author form explicitly orders one swapped range. Locate
            # each mention via sentinels; when numerically equal keep distinct spans.
            marked=words(f.format(lo='qqlowerzz',hi='qqupperzz',n=noun))
            idx=tuple(sum(z[l] in ('qqlowerzz','qqupperzz') for l in range(z.index(q))) for z,q in ((marked,'qqlowerzz'),(marked,'qqupperzz')))
            for j,q in enumerate(qs):
                lbl=3 if a>b else (2 if a<b and j==0 else (0 if j==0 else 1))
                text=words(base)+('|',)+words(q.format(n=noun))
                assert len([t for t in text if t.isdigit()])==2
                data.append((text,(a,b),idx,j,lbl))
    return data

def pack(rows,v):
    s=[];n=[];p=[];value=[];targets=[]
    for toks,numbers,idx,gold_q,lbl in rows:
        s.append(torch.tensor([v.get(gettok(x),1) for x in toks],dtype=torch.long))
        p.append([j for j,x in enumerate(toks) if x.isdigit()])
        n.append(torch.tensor([[pure_num(x)/100.,float(x[0].isdigit())] for x in toks],dtype=torch.float))
        seen_values=[int(x) for x in toks if x.isdigit()]
        assert tuple(seen_values[i] for i in idx)==numbers
        value.append(seen_values);targets.append((*idx,gold_q,lbl))
    pad=nn.utils.rnn.pad_sequence
    return pad(s,batch_first=True),pad(n,batch_first=True),torch.tensor(p),torch.tensor(value),torch.tensor(targets)

class Model(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.emb=nn.Embedding(n,32,padding_idx=0)
        self.seq=nn.GRU(34,48,batch_first=True,bidirectional=True)
        self.ptr=nn.Linear(192,2)
        self.query=nn.Linear(96,3)
        self.direct=nn.Linear(96,4)
    def forward(self,x,n,p):
        ok=x.ne(0)
        h,_=self.seq(torch.cat((self.emb(x),n),dim=-1))
        c=(h*ok[:,:,None]).sum(1)/ok.sum(1).clamp_min(1)[:,None]
        hh=h[torch.arange(len(x))[:,None],p]
        scores=self.ptr(torch.cat((hh,c[:,None,:].expand(-1,2,-1)),dim=-1)).transpose(1,2)
        return scores,self.query(c),self.direct(c)
def decode(lo_hi,goal):
    lo,hi=lo_hi[:,0],lo_hi[:,1]
    return torch.where(lo>hi,3,torch.where(goal>0,1,torch.where(lo==hi,0,2)))
def examine(m,D,arm):
    m.eval()
    allp=[]; pointers=[];goals=[]
    with torch.inference_mode():
        for x,n,p,v,t in zip(*(z.split(128) for z in D)):
            ptr,q,d=m(x,n,p)
            # Only two observed mentions: lower and upper must be distinct.
            best=ptr[:,0,0]+ptr[:,1,1]>=ptr[:,0,1]+ptr[:,1,0]
            chosen=torch.stack((~best,best),dim=1).long()
            act=q.argmax(1);pred=decode(v.gather(1,chosen),act) if arm==0 else d.argmax(1)
            allp.append(pred);pointers.append((chosen==t[:,:2]).all(1));goals.append(act==t[:,2])
    d=report(torch.cat(allp),D[-1][:,3],9)
    if arm==0:d.update(role_pairs=int(torch.cat(pointers).sum()),objective_argmax=int(torch.cat(goals).sum()))
    return d
def fit(T,D,held,v,seed,steps,progress):
    torch.manual_seed(seed);m=[Model(v),Model(v)];m[1].load_state_dict(m[0].state_dict())
    opt=[torch.optim.AdamW(n.parameters(),lr=.002,weight_decay=.01) for n in m]
    r=random.Random(seed+4601);best=[None]*2
    s=time.monotonic()
    for i in range(1,steps+1):
        ix=r.choices(range(len(T[0])),k=24)
        x,n,p,vv,y=(z[ix] for z in T)
        for arm,(n0,o) in enumerate(zip(m,opt)):
            n0.train();o.zero_grad(set_to_none=True)
            ptr,q,d=n0(x,n,p)
            if arm==0:
                loss=F.cross_entropy(ptr.flatten(0,1),y[:,:2].flatten())+F.cross_entropy(q,y[:,2])
            else:loss=F.cross_entropy(d,y[:,3])
            loss.backward();nn.utils.clip_grad_norm_(n0.parameters(),1.);o.step()
            if i%150==0 or i==steps:
                z=examine(n0,D,arm);key=(z['complete_groups'],z['correct'],-i)
                if best[arm] is None or key>best[arm][0]:
                    best[arm]=(key,i,z,{k:w.detach().clone() for k,w in n0.state_dict().items()})
        if i%300==0 or i==steps:journal(progress,'optimizer_progress',seed=seed,step=i,elapsed_s=time.monotonic()-s)
    rows=[]
    for arm,(key,k,d,w) in enumerate(best):
        n0=m[arm];n0.load_state_dict(w)
        rows.append(dict(arm=('pointer_roles_then_exact','direct_class')[arm],dev=d,step=k,
                         held={j:examine(n0,E,arm) for j,E in held.items()}))
    return dict(seed=seed,rows=rows,wall=time.monotonic()-s)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--progress',required=True)
    p.add_argument('--threads',type=int,required=True);p.add_argument('--steps',type=int,default=1200);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    T=panel(800,37,(0,1,2,3),DOMAINS,2,55)
    D=panel(130,83,(0,1,2,3),DOMAINS,2,55)
    # Distinct parent numeric pairs even inside the same template fold.
    train_modules={T[i][0] for i in range(len(T))}; D=[z for i in range(0,len(D),9) if not any(x[0] in train_modules for x in D[i:i+9]) for z in D[i:i+9]]
    assert len(D)>=300
    held={}
    for typ,forms in [('seen_orientation',(0,1,2,3)),('new_surface',(4,5,6))]:
        for values,l,h in [('in_band',2,55),('out_of_band',60,96)]:
            x=panel(160,99+len(held),forms,DOMAINS,l,h)
            if typ=='seen_orientation' and values=='in_band':
                inp=train_modules|{z[0] for z in D}
                x=[z for i in range(0,len(x),9) if not any(w[0] in inp for w in x[i:i+9]) for z in x[i:i+9]]
            held[f'{typ}__{values}']=x
    v={w:i+2 for i,w in enumerate(sorted({gettok(w) for toks,*_ in T for w in toks}))}
    packed={k:pack(x,v) for k,x in held.items()}
    T,D=pack(T,v),pack(D,v)
    assert not Path(a.progress).exists()
    rows=[]
    journal(a.progress,'begin',train=len(T[0]),dev=len(D[0]),classes={k:len(p[0]) for k,p in packed.items()})
    for seed in (37,83):
        m=fit(T,D,packed,len(v)+2,seed,a.steps,a.progress);rows.append(m)
        journal(a.progress,'seed_closed',data=m);print(m,flush=True)
    atomic_json(a.out,dict(route='factorial_pointer_roles_exact_composition',rows=rows,dev=len(D[0]),steps=a.steps,
        test_cells={k:len(p[0]) for k,p in packed.items()},
        caveat='Authored synthetic grouped diagnostics only; no inference on real words. Structured exact executor is not learned arithmetic. Designed template roles may be extracted with a finite grammar; do not deploy this result.'))
if __name__=='__main__':main()

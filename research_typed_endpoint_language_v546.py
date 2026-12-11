"""Matched scratch comparison: lexical clause to typed start/finish interval."""
from collections import Counter
import argparse,itertools,re
from pathlib import Path
from random import Random
import torch
from torch import nn
from torch.nn import functional as F
from experiment_queue import atomic
from research_typed_temporal_bounds_v545 import validate,reduced,closure
# In all custom clauses the named source endpoint happens before the named target,
# and amount is a minimum or maximum difference as expressed in the sentence.
TRAIN=[
 ('{t} must occur {q} GAP after {s}.','at least','at most'),
 ('The delay from {s} to {t} is {q} GAP.','not less than','not more than'),
 ('After {s}, allow {q} GAP before {t}.','a minimum of','a maximum of'),
 ('{t} follows {s} with {q} GAP of separation.','no less than','no more than'),
 ('Between {s} and the subsequent {t} there are {q} GAP.','at least','at most'),
 ('Relative to {s}, {t} is delayed {q} GAP.','a minimum of','a maximum of'),
 ('Ensure {t} comes after {s} by {q} GAP.','not less than','not more than'),
 ('A wait of {q} GAP separates {s} from the later {t}.','at least','at most')]
HELD=[
 ('{s} starts the clock; {t} cannot be earlier than GAP on that clock.','',None),
 ('{s} starts the clock; {t} cannot be later than GAP on that clock.',None,''),
 ('GAP is the required lower bound on elapsed time from {s} to {t}.','',None),
 ('GAP is the permitted upper bound on elapsed time from {s} to {t}.',None,''),
 ('Measure from {s} until {t}; the interval must be GAP or longer.','',None),
 ('Measure from {s} until {t}; the interval must be GAP or shorter.',None,''),
 ('Once {s} occurs, do not allow {t} within the first GAP.','',None),
 ('Once {s} occurs, require {t} within GAP.',None,''),
 ('{t} needs a delay of GAP or greater, timed from {s}.','',None),
 ('{t} needs a delay of GAP or less, timed from {s}.',None,'')]
Wtrain=[('the start of {a}','the finish of {a}'),
        ('when {a} begins','when {a} ends'),
        ('{a} opening','{a} closing'),
        ('{a} start','{a} finish')]
# For held syntax, report known endpoint vocabulary and disjoint endpoint synonyms separately.
Wnew=[('the onset of {a}','the completion of {a}'),
      ('the initiation of {a}','the termination of {a}'),
      ('{a} kickoff','{a} wrapup')]
classes=list(itertools.product(range(2),repeat=4)) # source tag, source endpoint, target endpoint, cmp upper
Q={x:i for i,x in enumerate(classes)}
def record(g,syntax,endpoint):
    y=g.choice(classes);di,sa,tb,up=y
    forms=[(s,p[up]) for s,*p in syntax if p[up] is not None]
    s,phrase=g.choice(forms);f=g.choice(endpoint);k=g.choice(endpoint)
    s=s.format(s=f[sa].format(a=('nodea','nodeb')[di]),t=k[tb].format(a=('nodeb','nodea')[di]),q=phrase)
    return tuple(re.findall(r'\w+',s.lower())),Q[y]
def vmap(train):
    vocab={'nodea':2,'nodeb':3}
    for w in sorted({w for t,_ in train for w in t}):
        if w not in vocab:vocab[w]=len(vocab)+2
    return vocab
def batch(data,ids,v):
    rows=[data[i] for i in ids];L=max(len(r[0]) for r in rows)
    return (torch.tensor([[v.get(w,1) for w in s]+[0]*(L-len(s)) for s,y in rows]),torch.tensor([y for s,y in rows]))

class Net(nn.Module):
    def __init__(self,n,aux):
        super().__init__();self.aux=aux
        self.e=nn.Embedding(n,28,padding_idx=0)
        self.r=nn.GRU(28,40,bidirectional=True,batch_first=True)
        self.att=nn.Linear(80,1)
        self.out=nn.Sequential(nn.Linear(240,80),nn.Tanh(),nn.Linear(80,16))
        self.endpoint=nn.Sequential(nn.Linear(80,26),nn.Tanh(),nn.Linear(26,2))
        self.role=nn.Linear(160,2);self.comp=nn.Linear(80,2)
        self.register_buffer('defs',torch.tensor(classes))
    def forward(self,x):
        z,_=self.r(self.e(x))
        # Batching and right padding could affect backward RNN; both arms share inputs.
        a=z[x==2]; b=z[x==3]
        at=self.att(z).squeeze(-1).masked_fill(x==0,-100000).softmax(1)
        g=(at[:,:,None]*z).sum(1)
        y=self.out(torch.cat([a,b,g],1))
        au=(self.endpoint(a),self.endpoint(b),self.role(torch.cat([a,b],1)),self.comp(g))
        return y,au
    def joint(self,x):
        y,(a,b,r,c)=self(x)
        if not self.aux:return y
        d,sa,tb,up=self.defs.T
        a=b.new_tensor(1)*a.log_softmax(1);b=b.log_softmax(1);r=r.log_softmax(1);c=c.log_softmax(1)
        return y+(a[:,torch.where(d==0,sa,tb)]+b[:,torch.where(d==0,tb,sa)]+r[:,d]+c[:,up])*.5

def typed(y,pair,gap):
    di,sa,tb,up=classes[y];s,t=pair if di==0 else pair[::-1]
    typ='SF'[sa]+'SF'[tb]
    # A maximum is an upper window in same orientation, plus a nonnegative difference.
    return [(t,s,typ[::-1],-gap),(s,t,typ,0)] if up else [(s,t,typ,gap)]

def answer(d,clauses,labels):
    R=[r for (pair,gap),y in zip(clauses,labels) for r in typed(y,pair,gap)]
    H=sum(d)+sum(k for _,k in clauses)
    n=len(d)
    G=closure(n+1,reduced(d,R,{}, {},H))
    if G is None:return None
    s=[G[n][i] for i in range(n)];w=max(s[i]+d[i] for i in range(n))
    assert validate(d,R,{}, {},w,s)
    assert closure(n+1,reduced(d,R,{}, {},w-1)) is None
    return w

def make(g,n,syntax,ep):
    roots=[]
    for _ in range(n):
        d=[g.randint(2,12) for i in range(5)]
        pairs=list(itertools.combinations(range(5),2));g.shuffle(pairs);pairs=pairs[:5]
        cs=[(p,g.randint(1,9)) for p in pairs]
        rows=[record(g,syntax,ep) for _ in cs]
        ys=[k for s,k in rows]
        a=answer(d,cs,ys)
        roots.append((d,cs,rows,a))
    return roots

def eval_graph(m,roots,v):
    rows=[r for d,c,u,a in roots for r in u]; guessed=[]; totals=Counter()
    with torch.inference_mode():
        for i in range(0,len(rows),64):
            x,_=batch(rows,range(i,min(i+64,len(rows))),v)
            pred=m.joint(x).argmax(1).tolist()
            guessed.extend(pred)
    for j,(d,c,rows,a) in enumerate(roots):
        base=guessed[j*5:j*5+5]; ys=[v for s,v in rows]
        p=answer(d,c,base)
        totals['roots']+=1;totals['clauses']+=len(rows)
        totals['exact_clauses']+=sum(x==y for x,y in zip(ys,base))
        totals['exact_programs']+=base==ys
        totals['same_feasibility']+=(a is None)==(p is None)
        totals['true_feasible']+=a is not None
        totals['correct_numeric_on_feasible']+=a is not None and p==a
        totals['numeric_collision_on_feasible']+=a is not None and p==a and base!=ys
        for k,key in enumerate(('direction','src_endpoint','dst_endpoint','comparator')):
            totals[key]+=sum(classes[y][k]==classes[x][k] for x,y in zip(ys,base))
    return totals

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True)
    p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    g=Random(546);T=[record(g,TRAIN,Wtrain) for i in range(4096)];v=vmap(T);R=Random(a.seed)
    validation={
      'new_graphs_same_clause_families':make(Random(197),128,TRAIN,Wtrain),
      'held_clause_families_known_endpoint_words':make(Random(197),128,HELD,Wtrain),
      'held_clauses_and_endpoint_words':make(Random(197),128,HELD,Wnew),
    }
    mods={'joint':Net(len(v)+2,False),'typed_aux':Net(len(v)+2,True)}
    mods['typed_aux'].load_state_dict(mods['joint'].state_dict())
    opt={k:torch.optim.AdamW(m.parameters(),lr=.002) for k,m in mods.items()}
    for it in range(1000):
        x,y=batch(T,R.sample(range(len(T)),40),v)
        ti=mods['joint'].defs[y]; d,sa,tb,up=ti.T
        aux=[torch.where(d==0,sa,tb),torch.where(d==0,tb,sa),d,up]
        for k,m in mods.items():
            opt[k].zero_grad(set_to_none=True)
            s,heads=m(x)
            loss=F.cross_entropy(s,y)
            if m.aux:loss=loss+sum(F.cross_entropy(l,b) for l,b in zip(heads,aux))*.3
            loss.backward();opt[k].step()
    out={alias:{name:eval_graph(m.eval(),rr,v) for name,m in mods.items()} for alias,rr in validation.items()}
    atomic(a.out,dict(route='typed_temporal_language_to_program',seed=a.seed,steps=1000,results=out,
       limitations='All language is independently authored synthetic, not the public source prose. Held panels include genuinely different authored families, not natural-language transfer. Coefficient and gap values supplied, downstream exact solver shared. Mixed reference feasibility randomly generated. Numeric collisions tracked separately.'))
if __name__=='__main__':main()

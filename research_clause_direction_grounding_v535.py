"""Two-seed learned direct-edge direction test with fixed entity anchors."""
import argparse,json,re
from itertools import permutations
from collections import Counter,defaultdict
from random import Random
from pathlib import Path
from functools import lru_cache
import torch
from torch import nn
from torch.nn import functional as F
from experiment_queue import atomic
from research_schedbench_binding_v510 import SHA,content
from research_rcpsp_milestone_v520 import STRUCTS,grammar,render,readings,norm

TRAIN=[
 "With {p} complete, {s} and {t} both become eligible.",
 "{s} and {t} stay blocked throughout {p}'s execution.",
 "Completion of {p} unlocks {s} together with {t}.",
 "The earliest starts for {s} and {t} depend upon finalizing {p}.",
 "Proceed with {s} and {t} once the work on {p} is done.",
 "{p} acts as a gate: only its completion unlocks {s} and {t}.",
 "Finish {p}, then {s} and {t} may be opened.",
 "{s} and {t} need the completed work from {p}.",
 "Until {p} is finished, {s} and {t} remain frozen."
]
HELD=[
 "Treat completion of {p} as the trigger allowing {s} plus {t} to begin.",
 "Block {s} as well as {t} up to the completion of {p}.",
 "{p} is the activity whose end enables work on {s} and {t}.",
 "Neither {s} nor {t} can start without the completion of {p}."
]
TOK=re.compile(r'<[abc]>|[a-z]+|[^\w\s]')
def masked(line,names,a,b):
    pp=re.compile(r'(?<!\w)(?:'+'|'.join(map(re.escape,sorted(names,key=len,reverse=True)))+r')(?!\w)',re.I)
    z=pp.sub(lambda m:'<a>' if norm(m[0])==a else '<b>' if norm(m[0])==b else '<c>',line.lower())
    return TOK.findall(z)
def targeted(line,parent,others,names,stem):
    G=(parent,*others);s=[]
    for a,b in permutations(G,2):
        tt=masked(line,names,a,b)
        if tt.count('<a>')!=1 or tt.count('<b>')!=1:continue
        label=0 if a==parent else 1 if b==parent else 2
        mark='<a>' if a==parent else '<b>' if b==parent else '<c>'
        if mark!='<c>' or tt.count('<c>')==1:
            s.append((tt,label,tt.index(mark),stem))
    return s
def synthetic(templates,partition,n):
    rs=Random(partition);rows=[]
    nouns=['sample','batch','tray','report','test','index','ticket','box','cart','parcel','case','binder','readout']
    descriptors=['red','blue','round','south','north','plain','yellow','orange','white','black','green','navy']
    for q in range(n):
        f=rs.choice(templates)
        P,S,T=rs.sample([a+' '+b for a in descriptors for b in nouns],3)
        rows.extend(targeted(f.format(p=P,s=S,t=T),P,(S,T),(P,S,T),f'synth-{q}'))
    return rows
def archive(bench,structs,manifest):
    allow={r['source_instance'] for r in json.loads(manifest.read_text())['rcpsp_single_mode_instances'] if r['disposition']=='confirmation_only'}
    G=grammar(json.loads(content(structs,STRUCTS)));rows=[];used=set()
    for d in map(json.loads,content(bench,SHA).splitlines()):
        k=d['source_instance']
        if k not in allow:continue
        n=int(re.match(r'j(120|90|60|30)',k)[1]);body,why=render(d['problem_text'],G,n+2)
        assert body and not why
        cap,nodes,E,c=body
        @lru_cache(None)
        def split(s):
            out=[]
            for w in nodes:
                if not s.startswith(w):continue
                tail=s[len(w):].strip()
                if not tail:out.append((w,));continue
                z=re.match(r'^(?:,\s*(?:and\s+)?|and\s+)(.+)$',tail)
                if z:out.extend((w,*jj) for jj in split(z[1]))
            return out
        for line in d['problem_text'].splitlines():
            cl=set()
            for f in readings(line.strip(),G['edge']):
                parent=norm(f['predecessor']);t=norm(f.get('successor',f.get('successor_lower',f.get('successor_list',''))))
                if parent in nodes:
                    for succ in split(t):
                        if all((parent,j) in E for j in succ):cl.add((parent,succ))
            if len(cl)!=1:continue
            parent,others=cl.pop()
            # Scope is edges expressed in this clause, not all DAG paths.
            rows+=targeted(line,parent,others,tuple(nodes),k)
        used.add(k)
    assert used==allow
    return rows

class Net(nn.Module):
    def __init__(self,d):
        super().__init__();self.e=nn.Embedding(d,32,padding_idx=0)
        self.conv=nn.Conv1d(32,40,5,padding=2)
        self.ctx=nn.GRU(40,28,batch_first=True,bidirectional=True)
        self.att=nn.Sequential(nn.Linear(168,40),nn.Tanh(),nn.Linear(40,1))
        self.out=nn.Sequential(nn.Linear(168,44),nn.GELU(),nn.Linear(44,3))
    def forward(self,x):
        B,L=x.shape;f=self.conv(self.e(x).transpose(1,2)).transpose(1,2).tanh()
        z,_=self.ctx(f)
        a=z[(x==2)];b=z[(x==3)]
        pair=torch.cat([a,b],1)
        tok=torch.cat([z,pair[:,None,:].expand(-1,L,-1)],-1)
        ab=self.att(tok).squeeze(-1).masked_fill(x==0,-1e5)
        g=(z*ab.softmax(1)[:,:,None]).sum(1)
        return self.out(torch.cat([pair,g],-1)),ab

def batch(rows,idx,v):
    out=[]
    for i in idx:
        t,y,p,k=rows[i];out.append(([v.get(w,1) for w in t],y,p))
    L=max(len(row[0]) for row in out)
    return torch.tensor([x+[0]*(L-len(x)) for x,y,p in out]),torch.tensor([y for x,y,p in out]),torch.tensor([p for x,y,p in out])

def metrics(rows,pred):
    C=Counter();P=Counter();Y=Counter();directed=defaultdict(list);all_case=defaultdict(list)
    for (x,y,p,c),z in zip(rows,pred,strict=True):
        C[y]+=1;Y[y]+=z==y
        if y==2:P['false_edges_on_siblings']+=z!=y
        all_case[c].append(z==y)
    return dict(accuracy=sum(Y.values()),n=len(rows),by_class={k:[Y[k],C[k]] for k in range(3)},
       false_sibling_edges=P['false_edges_on_siblings'],root_count=len(all_case),complete_roots=sum(all(v) for v in all_case.values()))

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed);rng=Random(a.seed+22)
    train=synthetic(TRAIN,5163,1500)
    held=synthetic(HELD,6156,230)
    other=archive(a.root/'data.jsonl',a.root/'rcpsp-sm-structs.json',a.manifest)
    v={'<a>':2,'<b>':3,'<c>':4}
    for k in sorted({x for j,y,p,c in train for x in j}):
        if k not in v:v[k]=len(v)+2
    base=Net(len(v)+2);aux=Net(len(v)+2);aux.load_state_dict(base.state_dict())
    models={'without_parent_aux':base,'with_parent_aux':aux}
    optim={k:torch.optim.AdamW(m.parameters(),lr=.002) for k,m in models.items()}
    for i in range(1000):
        X,Y,P=batch(train,rng.sample(range(len(train)),48),v)
        for k,m in models.items():
            o=optim[k];o.zero_grad(set_to_none=True);pred,ptr=m(X)
            loss=F.cross_entropy(pred,Y)
            if k=='with_parent_aux':loss+=.25*F.cross_entropy(ptr,P)
            loss.backward();o.step()
    out={}
    for name,rows in [('new_authored_controls',held),('audited_generated_confirmation_roots',other)]:
        o={'word_order_only':metrics(rows,[int(s.index('<a>')>s.index('<b>')) for s,y,p,c in rows])}
        for k,m in models.items():
            m.eval();lab=[]
            with torch.inference_mode():
                for i in range(0,len(rows),64):
                    X,Y,P=batch(rows,range(i,min(i+64,len(rows))),v);z,_=m(X);lab+=z.argmax(1).tolist()
            o[k]=metrics(rows,lab)
        out[name]=o
    atomic(a.out,dict(route='precedence_direction_two_anchors',seed=a.seed,steps=1000,train_cases=len(train),tested=out,
      notes='Training uses own synthetic grammar only. Benchmark uses generated clauses from parameter-separated clean roots, no original objective labels. Activity anchors are given; classifier identifies the *direct edge expressed in this clause*, not graph extraction, scheduling quality, or human-language generalization.'))
if __name__=='__main__':main()

"""Small scratch rankers for author premise retrieval, not mathematical proving."""
import argparse, random, math
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from audit_leandojo_premise_provenance_v284 import collect,metric
from audit_leandojo_exports_v281 import SHAPE,hashtext
from experiment_queue import atomic

def dataset(p):
    _lib,cited,pairs,seen,_cov=collect(p)
    out=defaultdict(list)
    for d,rows in pairs.items():
        dedup=set()
        for (n,key,sf,gold),(f,s,alt,q,g) in sorted(rows.items()):
            if d!='fit' and key in seen:continue
            if (g,s,q) in dedup:continue
            dedup.add((g,s,q))
            nkey=hashtext(repr((n,sf,gold,alt,g)))
            label=int(nkey[0],16)%2
            candidate=(q,s) if label else (s,q)
            out[d].append((nkey,g,candidate,label,(sf,gold) not in cited))
    assert {a:len(b) for a,b in out.items()}=={'fit':318,'Combinatorics':3,'MeasureTheory':37,'NumberTheory':11}
    return out
def windows(ts,n,mode):
    if mode=='shuffled':
        ts=list(ts);random.Random(int(hashtext(repr(tuple(ts)))[:16],16)).shuffle(ts)
    return Counter(zip(*(ts[i:] for i in range(n))))
def cross(g,c,mode):
    G=tuple(SHAPE.findall(g));C=tuple(SHAPE.findall(c))
    a=Counter(G);b=Counter(C);tot=sum((a&b).values())
    shared=[metric(g,c),len(G)/100,len(C)/100,abs(len(G)-len(C))/100,tot/max(1,len(G)),tot/max(1,len(C)),
          len(a)/max(1,len(G)),len(b)/max(1,len(C)),sum(x.isalpha() for x in C)/max(1,len(C))]
    ordered=[]
    for n in (2,3):
        p=windows(G,n,mode);q=windows(C,n,mode);same=p&q
        ordered += [sum(same.values())/max(1,sum(p.values())),
                    sum(same.values())/max(1,sum(q.values())),len(same)/max(1,len(p.keys()|q.keys()))]
        buckets=[0.0]*16
        for k,v in same.items():
            h=int(hashtext(repr(k))[:8],16)
            buckets[h%16]+=v*(1 if (h//16)%2 else -1)
        ordered += [x/max(1.,math.sqrt(len(C)*len(G))) for x in buckets]
    return shared+ordered
def encode(rows,mode):
    return torch.tensor([[cross(g,c,mode) for c in cs] for _,g,cs,_,_ in rows]),torch.tensor([y for _,_,_,y,_ in rows])
def execute(a):
    torch.set_num_threads(a.threads)
    d=dataset(a.source);fit=d['fit']; others=[(s,r) for s,rr in sorted(d.items()) if s!='fit' for r in rr]
    X,y=encode(fit,a.mode);Z,w=encode([v for _,v in others],a.mode)
    torch.manual_seed(a.seed)
    net=nn.Sequential(nn.Linear(X.shape[-1],48),nn.Tanh(),nn.Linear(48,1))
    init=sha256(b''.join(x.detach().numpy().tobytes() for x in net.parameters())).hexdigest()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    gen=torch.Generator().manual_seed(a.seed+99)
    for _ in range(110):
        i=torch.randint(len(X),(48,),generator=gen)
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(net(X[i]).squeeze(-1),y[i]);loss.backward();opt.step()
    stats=defaultdict(Counter)
    with torch.no_grad():
        pred=net(Z).squeeze(-1)
        diffs=(pred[torch.arange(len(w)),w]-pred[torch.arange(len(w)),1-w]).tolist()
        lexical=(Z[torch.arange(len(w)),w,0]-Z[torch.arange(len(w)),1-w,0]).tolist()
    for (s,r),e,l in zip(others,diffs,lexical):
        for k in ('all',s,'citation_novel') if r[-1] else ('all',s):
            t=stats[k];t['rows']+=1;t['correct']+=int(e>1e-8);t['tie']+=int(abs(e)<=1e-8)
            t['jaccard_correct']+=int(l>1e-8);t['jaccard_tie']+=int(abs(l)<=1e-8)
    a.weights.parent.mkdir(parents=True,exist_ok=True)
    torch.save(net.state_dict(),a.weights)
    return dict(fit_rows=len(fit),eval_rows=len(others),stats={k:dict(v) for k,v in stats.items()},
         mode=a.mode,seed=a.seed,parameters=sum(x.numel() for x in net.parameters()),initial_sha=init,
         weights_sha=sha256(a.weights.read_bytes()).hexdigest(),
         fit_seal=hashtext(repr(sorted(row[0] for row in fit))),held_seal=hashtext(repr(sorted(r[0] for _,r in others))),
         scope='observed same-file imported premise reference retrieval; not correctness of rejected alternative')
def check():
    a=cross('a + b = c','b + a = c','true')
    b=cross('a + b = c','b + a = c','shuffled')
    assert len(a)==len(b)==47 and a[:9]==b[:9] and a[9:]!=b[9:]
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','out','weights'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);p.add_argument('--seed',type=int,choices=(73,181),required=True)
    p.add_argument('--mode',choices=('true','shuffled'),required=True)
    a=p.parse_args();check();atomic(a.out,execute(a))

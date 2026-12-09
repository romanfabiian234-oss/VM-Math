"""Small budget allocation ranker for already-verified formal proof candidates."""
import argparse,json,math,random
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from audit_metamath_segment_search_v296 import H
from audit_metamath_allocation_panel_v301 import summarize,sim
from experiment_queue import atomic
GOOD='verified two-action'
BAD='no completion in supplied budget'
def counts(a,b):
    aa,bb=Counter(a),Counter(b);k=sum((aa&bb).values())
    return k/max(1,len(a)),k/max(1,len(b))
def shuffle(t):
    s=list(t);random.Random(int(H(tuple(s))[:16],16)).shuffle(s);return tuple(s)
def ngrams(t,n):
    return set(zip(*(t[i:] for i in range(n))))
def measures(t,x,n):
    a,b=ngrams(t,n),ngrams(x,n)
    return len(a&b)/max(1,len(a|b)),len(a&b)/max(1,len(a))
def feats(f,g,c,mode):
    f=tuple(tuple(q) for q in f);g=tuple(g);c=tuple(c)
    cf=sorted((sim(c,a) for a in f),reverse=True)+[0,0]
    kg,kc=counts(g,c)
    basic=[len(c)/92,len(g)/92,abs(len(g)-len(c))/92,sim(g,c),kg,kc,cf[0],cf[1],sum(cf)/len(f),
           len(f)/12,len(set(c))/max(1,len(c)),sum(x in ('=','->','<->','e.') for x in c)/8]
    if mode=='shuffled':f=tuple(shuffle(x) for x in f);g=shuffle(g);c=shuffle(c)
    seq=[]
    for n in (2,3,4):
        p,q=measures(c,g,n)
        k=sorted((measures(c,a,n)[0] for a in f),reverse=True)+[0,0]
        seq.extend((p,q,k[0],k[1],sum(k)/len(f)))
        for a in (g, *f[:3]):
            v=0
            for u,w in zip(c,a):
                if u!=w:break
                v+=1
            seq.append(v/max(1,min(len(a),len(c))))
    # Pad when roots supply only 2 actual facts; both variants identical.
    return basic+seq+[0.]*(39-len(basic)-len(seq))
def score(rows,policy):
    count=defaultdict(Counter)
    for i,r in enumerate(rows):
        pp=r['candidate'];g=r['goal'];f=r['facts'];ok={j for j,(c,s) in enumerate(pp) if s==GOOD}
        if isinstance(policy,str):
            key= {'shortest':lambda c:(len(c),c),'goal':lambda c:(-sim(c,g),len(c),c),
                  'context':lambda c:(-max(sim(c,a) for a in f),len(c),c)}[policy]
            order=sorted(range(len(pp)),key=lambda j:key(pp[j][0]))
        else:order=sorted(range(len(pp)),key=lambda j:(-policy[i][j],j))
        for name in ('all',r['kind']):
            k=count[name];k['roots']+=1;k['ceiling']+=bool(ok)
            k['top1 proofs']+=bool(ok&set(order[:1]));k['top2 proofs']+=bool(ok&set(order[:2]))
    return {k:dict(v) for k,v in count.items()}
def run(a):
    torch.set_num_threads(a.threads)
    p=json.loads(a.panel.read_text());r=json.loads(a.receipt.read_text());rows=p['rows']
    proof_seal=H(sorted((v['group'],v['root'],v['template']) for v in rows))
    if proof_seal!=r['panel_seal'] or not r['volume_only']:raise ValueError('frozen panel unavailable')
    fit=[q for q in rows if q['group']=='fit'];held=[q for q in rows if q['group']=='held']
    baseline={m:score(held,m) for m in ('shortest','goal','context')}
    ceiling=max(b['all']['ceiling'] for b in baseline.values())
    if ceiling-max(b['all']['top1 proofs'] for b in baseline.values())<5:raise ValueError('no room for registered improvement')
    hx=[];hr=[]
    for i,q in enumerate(held):
        hr.append(len(q['candidate']))
        hx.extend(feats(q['facts'],q['goal'],c,a.mode) for c,_ in q['candidate'])
    gen=torch.Generator().manual_seed(a.seed+17)
    pair=[]
    for q in fit:
        pos=[feats(q['facts'],q['goal'],x,a.mode) for x,v in q['candidate'] if v==GOOD]
        neg=[feats(q['facts'],q['goal'],x,a.mode) for x,v in q['candidate'] if v==BAD]
        if pos and neg:pair.append((pos,neg))
    assert len(pair)>=40
    torch.manual_seed(a.seed)
    net=nn.Sequential(nn.Linear(39,40),nn.Tanh(),nn.Linear(40,1))
    init=sha256(b''.join(x.detach().numpy().tobytes() for x in net.parameters())).hexdigest()
    optim=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.012)
    rnd=random.Random(a.seed+121)
    for _ in range(160):
        ix=torch.randint(len(pair),(40,),generator=gen).tolist()
        u=torch.tensor([rnd.choice(pair[i][0]) for i in ix]);v=torch.tensor([rnd.choice(pair[i][1]) for i in ix])
        optim.zero_grad(set_to_none=True);loss=F.softplus(-(net(u)-net(v))).mean();loss.backward();optim.step()
    with torch.no_grad():vals=net(torch.tensor(hx)).squeeze(-1).tolist()
    it=iter(vals)
    result=score(held,[[next(it) for _ in range(k)] for k in hr])
    a.weights.parent.mkdir(parents=True,exist_ok=True);torch.save(net.state_dict(),a.weights)
    return dict(mode=a.mode,seed=a.seed,params=sum(x.numel() for x in net.parameters()),initial_sha=init,panel_seal=proof_seal,
        fit_roots=len(fit),qualified_fit_roots=len(pair),held_roots=len(held),scores=result,baselines=baseline,
        weights_sha=sha256(a.weights.read_bytes()).hexdigest(),
        scope='offline exact-proof outcomes at common one/two candidate attempt budget; no new mathematical rules learned')
def check():
    f=[('A','+','B'),('C','-','B')];g=('A','=','B');c=('A','+','B','<-','C')
    a=feats(f,g,c,'ordered');b=feats(f,g,c,'shuffled')
    assert len(a)==len(b)==39 and a[:12]==b[:12] and a[12:]!=b[12:]
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('panel','receipt','weights','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--mode',choices=('ordered','shuffled'),required=True);p.add_argument('--seed',type=int,choices=(83,137),required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,run(a))

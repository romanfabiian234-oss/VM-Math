"""Controlled ablation of role-aware signed rank codeword supervision.

TRAIN diagnostics only. Same trunk, decoder, optimizer, minibatches, seeds,
loss weight and number of updates per paired comparison. No test access.
"""
from collections import Counter,defaultdict
from pathlib import Path
import random,json,hashlib,time,math
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
import d12xar_study_data as R
S=R.S;E=R.E
PIN='5f0332fab0e26a7f3c0a8e916eaede5a343e5bf459faa10183c5165c3db4c640'
SEEDS=(1709,2027,3263)
ARMS=('direct','rank','random','frequency')
REPS,TABLE=S.build()
LOOKUP={E.key(p):k for k,p in enumerate(REPS)}
SHAPE=[S.D.Q.orbit(p)for p in REPS]
SYMBOLS=torch.tensor([[sorted(set(row)).index(v)for v in row]for row in TABLE]).T.contiguous()
assert SYMBOLS.shape==(80,18) and SYMBOLS.max().item()==6
def label(row):return LOOKUP[E.key(row[1])]

def features(t):
    # Identical text-only features; auxiliary answer and labels never used.
    n=len(t);s=Counter();bounds=[j for j,w in enumerate(t)if w in ('.','?','!')]
    start=0
    for i,w in enumerate(t):
        for width in (1,2,3):
            if i+width>n:break
            phrase=t[i:i+width]
            s[('words',phrase)]+=1
            s[('position',min(2,3*i//n),phrase)]+=1
            if width==1:s[('clause',min(start,2),w)]+=1
        if w in ('.','?','!'):start+=1
    slots=[j for j,w in enumerate(t)if w=='<n>']
    # The synthetic task uses named input roles as natural tokens, not
    # parsed slot numbers. Local contexts add no rule or arithmetic feature.
    for j,i in enumerate(slots):
        for delta in range(-5,6):
            if delta and 0<=i+delta<n:
                s[('slot',j,delta,t[i+delta])]+=1
                s[('slot_side',j,delta>0,t[i+delta])]+=1
    return s

def matrix(tr,va):
    x=[features(t)for t,*_ in tr+va]
    freq=Counter(k for r in x[:len(tr)]for k in r)
    vocab={k:j for j,k in enumerate(sorted(k for k,v in freq.items()if 2<=v<len(tr)))}
    vals=np.zeros((len(x),len(vocab)),np.float32)
    for j,r in enumerate(x):
        for k,v in r.items():
            if k in vocab:vals[j,vocab[k]]=math.sqrt(v)
    return F.normalize(torch.from_numpy(vals),dim=1)*8

def code_for(y,arm,seed):
    rng=random.Random(9331+seed);n=torch.bincount(y,minlength=80)
    seq=list(range(80))
    if arm=='random':rng.shuffle(seq)
    elif arm=='frequency':
        groups=defaultdict(list)
        for i,num in enumerate(n.tolist()):groups[num].append(i)
        for block in groups.values():
            rng.shuffle(block)
            for j,k in enumerate(block):seq[k]=block[j-1]
    assert sorted(seq)==list(range(80))
    q=SYMBOLS[seq]
    counts=lambda c: F.one_hot(c[y],7).sum(0)
    equal=torch.equal(counts(SYMBOLS),counts(q))
    if arm=='frequency':assert equal
    return q,dict(marginal_equal=equal,classes_reassigned=sum(i!=v for i,v in enumerate(seq)),
        train_reassigned=sum(int(n[i])for i,v in enumerate(seq)if i!=v))

def setup():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
class Language(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.trunk=nn.Sequential(nn.Linear(n,112),nn.LayerNorm(112),nn.GELU(),nn.Dropout(.16))
        self.output=nn.Linear(112,80+18*7)
    def forward(self,x):
        z=self.output(self.trunk(x))
        return z[:,:80],z[:,80:].reshape(-1,18,7)

def fit(x,y,seed,arm,events=144):
    torch.manual_seed(seed)
    net=Language(x.shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.007,weight_decay=.01)
    words,meta=code_for(y,arm,seed)
    sample=torch.Generator().manual_seed(827+seed)
    path=[];n=len(y)
    for step in range(events):
        idx=torch.randint(n,(48,),generator=sample)
        direct,code=net(x[idx]);truth=y[idx]
        a=F.cross_entropy(direct,truth)
        b=F.cross_entropy(code.flatten(0,1),words[truth].flatten())
        loss=a+(0. if arm=='direct'else 1.)*b
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        path.append([float(a.detach()),float(b.detach())])
    assert all(torch.isfinite(v).all()for v in net.parameters())
    with torch.inference_mode():
        net.eval()
        raw,z=net(x[n:])
        z=z.log_softmax(-1)
        # Mean log-symbol probabilities repeated across correlated probes
        # are not an independent likelihood. Fixed factor of 3 is diagnostic.
        sim=torch.einsum('btj,ctj->bc',z,F.one_hot(words,7).to(z.dtype))/18
        zscores=dict(head=raw.numpy(),code=sim.numpy(),joint=(raw+3*sim).numpy())
        if arm=='direct':zscores=dict(head=raw.numpy())
        meta.update(digest=R.digest(path),steps=len(path),nparams=sum(p.numel()for p in net.parameters()),
           forecast=hashlib.sha256(raw.numpy().tobytes()).hexdigest(),training_hits=int((net(x[:n])[0].argmax(1)==y).sum()))
    return zscores,meta

def outcomes(val,z,real,seen):
    m=Counter();exact=[];raw=[]
    for r,s in zip(val,z,strict=True):
        h=label(r);i=int(s.argmax());raw.append(i)
        m.update(n=1,raw=int(i==h),raw_shape=int(SHAPE[i]==SHAPE[h]))
        if real:
            values=[S.D.Q.value(p,r[2])for p in REPS]
            ok=np.array([y is not None for y in values])
            j=int(np.where(ok,s,-np.inf).argmax());assert ok[j]and values[h]==r[3]
            m.update(numeric=int(values[j]==r[3]),unchecked_illegal=int(not ok[i]))
        else:j=i
        exact.append(int(j==h))
        m.update(exact=int(j==h),shape=int(SHAPE[j]==SHAPE[h]))
        if h not in seen:m.update(novel=1,novel_exact=int(h==j))
    if not real:
        assert len(exact)%2==0
        assert all(val[i][1]==val[i+1][1]for i in range(0,len(val),2))
        m.update(pairs=len(exact)//2,complete=sum(x*y for x,y in zip(exact[::2],exact[1::2])),
          consistent=sum(x==y for x,y in zip(raw[::2],raw[1::2])))
    return m,exact
def study(src,mode,progress):
    x=R.synthetic();rows,h=R.natural(src);folds,_=R.grouping(rows)
    assert R.digest([x,rows,folds])==PIN
    results=[];history=[];seen_tasks=0
    for name,k,tr,te in R.sets(x,rows,folds):
        if (mode=='natural')!=(name=='natural'):continue
        seen_tasks+=1
        a=matrix(tr,te);y=torch.tensor(list(map(label,tr)))
        assert not {r[0]for r in tr}&{r[0]for r in te}
        for seed in SEEDS:
            previous=None;counts={};details={}
            for arm in ARMS:
                scores,obs=fit(a,y,seed,arm)
                details[arm]=obs
                history.append([name,k,seed,arm,obs['digest']])
                progress(history)
                for strategy,z in scores.items():
                    m,e=outcomes(te,z,mode=='natural',set(y.tolist()))
                    if previous is None:previous=e
                    m.update(win=sum(v>w for v,w in zip(e,previous)),loss=sum(v<w for v,w in zip(e,previous)))
                    counts[arm+'_'+strategy]=m
            results.append(dict(name=name,fold=k,seed=seed,dim=a.shape[1],scores=counts,metadata=details))
    assert seen_tasks==(3 if mode=='natural'else 5)
    totals={};gates={}
    for name in sorted(set(r['name']for r in results)):
        aggregate={}
        for seed in SEEDS:
            counts=defaultdict(Counter)
            for r in results:
                if r['seed']==seed and r['name']==name:
                    for key,c in r['scores'].items():counts[key].update(c)
            aggregate[seed]=counts
        totals[name]=aggregate
        delta=4 if mode=='natural'else 6
        gates[name]=all(all(q['rank_head']['exact']>=q[r]['exact']+delta for r in ['direct_head','random_head','frequency_head'])for q in aggregate.values())
    return dict(route='role_semantic_multitask',source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       data=PIN,mode=mode,torch=torch.__version__,seeds=SEEDS,arms=ARMS,runs=len(history),totals=totals,admission=gates,records=results,
       note='Primary rank_head vs direct, permuted and frequency permuted heads, +6 synthetic or +4 natural per seed. Joint/code secondary. No external evaluation. Repeated styles, folds and seeds are dependent.')


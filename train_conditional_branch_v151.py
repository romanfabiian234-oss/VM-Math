"""Learn when a math condition fires, including equality and missing facts."""
import argparse,random,re,time
from hashlib import sha256
from collections import Counter
from fractions import Fraction
from pathlib import Path
import torch
from torch import nn
from experiment_queue import atomic,read
from learned_arithmetic_chain import save

FIT=(('strict below',0),('is less than',0),('strict above',1),('is greater than',1),
     ('no more than',2),('at most',2),('at least',3),('not lower than',3))
HELD=(('falls short of',0),('under',0),('surpasses',1),('exceeds',1),
      ('does not exceed',2),('at the ceiling or below',2),('meets or exceeds',3),('no less than',3))
W=90
# Predeclared paraphrase features. Categories are lexical features, not ground-truth truth.
WORDS=(set('below less short under'.split()),
       set('above greater exceeds surpasses'.split()),
       set('no not does ceiling most meets least'.split()),
       set('lower more or'.split()))
def features(clause,v,t,arm):
    x=torch.zeros(W); words=re.findall('[a-z]+',clause)
    for q in words:x[int(sha256(q.encode()).hexdigest()[:6],16)%64]=1.
    w=set(words)
    x[64:68]=torch.tensor([bool(w&g) for g in WORDS])
    # A fixed phrase-family table is shared by both arms, resolving the
    # operator vocabulary only. It does not say whether a condition is true.
    phrase=next((name for name,_ in FIT+HELD if clause==name),None)
    if phrase is not None:
        sig=next(op for name,op in FIT+HELD if name==phrase)
        x[68+sig]=1
    x[72]=float(v is None);x[73]=float(t is None)
    if v is None or t is None:return x
    x[74]=min(1.,v/32);x[75]=min(1.,t/32)
    if arm=='difference':
        d=v-t
        x[76]=d/(3+abs(d))
        for i in range(4):
            x[77+i]=x[68+i]*x[76]
    return x
def label(v,t,op):
    if v is None or t is None:return 2
    return int((v<t,v>t,v<=t,v>=t)[op])
def dataset(fit):
    rng=random.Random(827 if fit else 863); out=[]
    thresholds=range(6,27) if fit else [32,63,125,991,4610,9000]
    for k,(phrase,op) in enumerate(FIT if fit else HELD):
        for i,t in enumerate(thresholds):
            diff=rng.choice([1,2,3,4,5]) if fit else [1,2,3,11,31,101][i]
            u=14+k+3*i; d=u+7+i
            for n,v in enumerate([t-diff,t,t+diff,None]):
                out.append((phrase,v,t, label(v,t,op),k*100+i,u,d,
                            'near_boundary' if (not fit and diff<=2) else 'other'))
    return out
def make(raw,arm):
    return torch.stack([features(c,v,t,arm) for c,v,t,*_ in raw]),torch.tensor([q[3] for q in raw])
def model():
    return nn.Sequential(nn.Linear(W,18),nn.Tanh(),nn.Linear(18,3))
def fit(a):
    cpu=time.process_time();raw=dataset(True);x,y=make(raw,a.arm)
    torch.manual_seed(a.seed);net=model();opt=torch.optim.AdamW(net.parameters(),lr=.008)
    a.out.parent.mkdir(parents=True,exist_ok=True);ck=a.out.parent/'resume.pt'
    contract=dict(arm=a.arm,seed=a.seed,steps=340,code=sha256(Path(__file__).read_bytes()).hexdigest())
    start=0
    if ck.exists():
        if not a.resume:raise FileExistsError(ck)
        p=torch.load(ck,weights_only=True)
        if p['contract']!=contract:raise ValueError('changed contract')
        net.load_state_dict(p['net']);opt.load_state_dict(p['opt']);start=p['step']
    for i in range(start+1,341):
        ix=torch.randint(len(x),(48,),generator=torch.Generator().manual_seed(a.seed*10000+i))
        loss=nn.functional.cross_entropy(net(x[ix]),y[ix])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if i%85==0:save(ck,dict(contract=contract,net=net.state_dict(),opt=opt.state_dict(),step=i))
    w=a.out.parent/'weights.pt';save(w,net.state_dict())
    atomic(a.out,dict(fit_rows=len(x),parameters=sum(p.numel() for p in net.parameters()),
         contract=contract,weights_sha256=sha256(w.read_bytes()).hexdigest(),cpu_seconds=time.process_time()-cpu))
def evaluate(a):
    raw=dataset(False);results={}
    for arm in ('clipped','difference'):
        x,y=make(raw,arm)
        for seed in (37,83):
            p=a.state/f'v151-condition-{arm}-{seed}';w=p/'weights.pt';rec=read(p/'result.json')
            if sha256(w.read_bytes()).hexdigest()!=rec['weights_sha256']:raise ValueError('weights changed')
            net=model().eval();net.load_state_dict(torch.load(w,weights_only=True))
            with torch.inference_mode(): sel=net(x).argmax(1).tolist()
            accum=Counter();bundle={}
            for prediction,r in zip(sel,raw,strict=True):
                _,v,t,truth,g,n,d,scope=r
                def finish(k):
                    return None if k==2 else Fraction(n,d)*(100 if k else 1)
                correct=prediction==truth
                accum['branch_right']+=correct
                accum['answer_right']+=finish(prediction)==finish(truth)
                accum['boundary_total']+=v==t
                accum['boundary_correct']+=v==t and correct
                accum['underdetermined_total']+=truth==2
                accum['underdetermined_correct']+=truth==2 and prediction==2
                accum['unwarranted_abstain']+=truth!=2 and prediction==2
                accum['near_total']+=scope=='near_boundary'
                accum['near_correct']+=scope=='near_boundary' and correct
                bundle[g]=bundle.get(g,True) and correct
            results[f'{arm}-{seed}']=dict(accum,all_four=sum(bundle.values()),groups=len(bundle))
    gain=min(results[f'difference-{i}']['all_four']-results[f'clipped-{i}']['all_four'] for i in (37,83))
    atomic(a.out,dict(results=results,minimum_gain=gain,rows=len(raw),
       scope='known operand roles; predeclared operator aliases; outcome and exact output format only, not raw-text plan extraction'))
def diag(a):
    q=read(a.state/'v152-conditions-held.json');out={}
    for k,v in q['results'].items():
        out[k]=dict(wrong_equality=v['boundary_total']-v['boundary_correct'],
                    wrong_missing=v['underdetermined_total']-v['underdetermined_correct'],
                    unwarranted_abstain=v['unwarranted_abstain'],
                    complete_groups=v['all_four'])
    atomic(a.out,dict(summary=out,scope='secondary near-threshold analysis, no new fit or data'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('out','state'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--mode',choices=('fit','eval','diag'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83));p.add_argument('--arm',choices=('clipped','difference'))
    p.add_argument('--threads',type=int,choices=(1,),required=True);p.add_argument('--resume',action='store_true')
    a=p.parse_args();torch.set_num_threads(a.threads)
    {'fit':fit,'eval':evaluate,'diag':diag}[a.mode](a)

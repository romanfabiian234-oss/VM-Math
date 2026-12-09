"""Per-mention role supervision; compare same-capacity global-role ablation."""
import argparse
from hashlib import sha256
from collections import Counter
from pathlib import Path
import itertools,re,time
import torch
from torch import nn
from experiment_queue import atomic,read
from learned_arithmetic_chain import save

FORMS=(('a decimal amount','a percentage'),('a decimal ratio','percent notation'),
       ('a fraction of one','a number out of a hundred'))
HELD_FORMS=(('a proportional decimal','a percent'),('the fractional value','a value per hundred'),
            ('a unitless ratio','percentage form'))
FIT_CUES=(('Please output','requested'),('Write the answer as','requested'),('I need','requested'),
          ('Do not use','refused'),('Avoid','refused'),('Reject','refused'),
          ('The chart mentions','described'),('A caption shows','described'),('The invoice lists','described'))
HELD_CUES=(('The answer box takes','requested'),('Enter your result in','requested'),('Give your final value as','requested'),
           ('Omit','refused'),('The rejected option is','refused'),('Do not enter','refused'),
           ('The example previously used','described'),('The table displays','described'),('The note mentions','described'))
ROLE={'requested':0,'refused':1,'described':2}
WORD=re.compile(r'[a-z]+')
# Fixed coarse cue families declared before tests. This is lexical inductive bias, not a fully raw-text LLM.
COARSE=(set('output write need answer takes enter give final'.split()),
        set('not avoid reject omit rejected'.split()),
        set('chart mentions caption shows invoice lists example previously used table displays note'.split()))
def pairs(split):
    cues=FIT_CUES if split=='fit' else HELD_CUES
    forms=FORMS if split=='fit' else HELD_FORMS
    by={r:[c for c,y in cues if y==r] for r in ROLE}
    for fs in forms:
        for order in itertools.permutations(ROLE):
            for a,b,c in zip(*(by[r] for r in order),strict=True):
                for switch in (0,1):
                    source=[(cue,role, (switch if role=='requested' else 1-switch)) for cue,role in zip((a,b,c),order)]
                    yield [(cue+' '+fs[fmt],r,fmt) for cue,r,fmt in source],switch

def phrase(s):
    w=set(WORD.findall(s.lower()))
    x=torch.zeros(68)
    for u in w:x[int(sha256(u.encode()).hexdigest()[:6],16)%64]=1.
    for k,g in enumerate(COARSE):x[64+k]=float(bool(w&g))
    x[67]=len(w)/12
    return x
def pack(split,arm):
    out=[];classes=[];choices=[];fmt=[]
    for case,label in pairs(split):
        xx=torch.stack([phrase(c) for c,_,_ in case])
        if arm=='global':xx=xx.amax(0,keepdim=True).expand_as(xx)
        out.append(xx);classes.append([ROLE[r] for _,r,_ in case]);choices.append(label);fmt.append([f for _,_,f in case])
    return torch.stack(out),torch.tensor(classes),torch.tensor(choices),torch.tensor(fmt)
def model():return nn.Sequential(nn.Linear(68,12),nn.Tanh(),nn.Linear(12,3))
def fit(a):
    tm=time.process_time();torch.manual_seed(a.seed)
    x,y,*_=pack('fit',a.arm);m=model();opt=torch.optim.AdamW(m.parameters(),lr=.007)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    ck=a.out.parent/'resume.pt'
    key=dict(arm=a.arm,seed=a.seed,code=sha256(Path(__file__).read_bytes()).hexdigest(),steps=320)
    start=0
    if ck.exists():
        if not a.resume:raise FileExistsError(ck)
        q=torch.load(ck,weights_only=True)
        if q['key']!=key:raise ValueError('patch changed')
        m.load_state_dict(q['m']);opt.load_state_dict(q['o']);start=q['step']
    for i in range(start+1,321):
        ix=torch.randint(len(x),(22,),generator=torch.Generator().manual_seed(a.seed*1000+i))
        loss=nn.functional.cross_entropy(m(x[ix]).flatten(end_dim=1),y[ix].flatten())
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if i%80==0:save(ck,dict(key=key,m=m.state_dict(),o=opt.state_dict(),step=i))
    w=a.out.parent/'weights.pt';save(w,m.state_dict())
    atomic(a.out,dict(examples=len(x),parameters=sum(p.numel() for p in m.parameters()),contract=key,
         weights_sha256=sha256(w.read_bytes()).hexdigest(),cpu_seconds=time.process_time()-tm))
def evaluate(a):
    results={}
    for arm in ('global','mention'):
        x,y,g,formats=pack('held',arm)
        for n in (37,83):
            p=a.state/f'v145-role-{arm}-{n}';meta=read(p/'result.json'); w=p/'weights.pt'
            if sha256(w.read_bytes()).hexdigest()!=meta['weights_sha256']:raise ValueError('bad frozen weights')
            net=model().eval();net.load_state_dict(torch.load(w,weights_only=True))
            with torch.inference_mode():
                preds=net(x);j=preds[:,:,0].argmax(1);pick=formats.gather(1,j[:,None]).flatten()
            right=pick.eq(g)
            results[f'{arm}-{n}']=dict(format_right=int(right.sum()),pair_both=int(right.reshape(-1,2).all(1).sum()),
                         correct_requested_mention=int(y.gather(1,j[:,None]).eq(0).sum()),
                         role_correct=int(preds.argmax(-1).eq(y).sum()))
    delta=min(results[f'mention-{n}']['pair_both']-results[f'global-{n}']['pair_both'] for n in (37,83))
    atomic(a.out,dict(results=results,minimum_gain=delta,pairs=len(g)//2,scope='presegmented synthetic clauses and fixed coarse vocabulary, no arithmetic'))
def corroborate(a):
    held=read(a.state/'v146-role-held.json')
    values={}
    for n in (37,83):
        r=held['results'][f'mention-{n}'];other=held['results'][f'global-{n}']
        values[str(n)]=dict(remaining_wrong_mentions=held['pairs']*2-r['correct_requested_mention'],
                            pair_margin=r['pair_both']-other['pair_both'])
    atomic(a.out,dict(results=values,scope='failure analysis on unchanged synthetic holdout'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('out','state'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--mode',choices=('fit','eval','diag'),required=True);p.add_argument('--arm',choices=('global','mention'))
    p.add_argument('--seed',type=int,choices=(37,83));p.add_argument('--threads',type=int,choices=(1,),required=True)
    p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(a.threads)
    {'fit':fit,'eval':evaluate,'diag':corroborate}[a.mode](a)

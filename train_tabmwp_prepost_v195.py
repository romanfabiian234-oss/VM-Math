"""Matched local role contexts: undirected duplicated bag vs pre/post."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from experiment_queue import atomic,read
from tabmwp_reversal_v190 import pack
from tabmwp_prepost_scope_v194 import block
from train_tabmwp_reversal_v191 import Net,SEEDS,STEPS,digest,feats,ids,terms,lossfn,predict,score,save,SLOTS

def feature(rows,arm):
    (q,f,c,m,o,_,p),y,v,z=feats(rows)
    loc=torch.zeros(len(rows),SLOTS,4,8,dtype=torch.long)
    for n,r in enumerate(rows):
        txt=terms(r['question'])
        for j,cell in enumerate(r['cells']):
            for axis,label in enumerate(cell[3:5]):
                w=terms(label)
                if not w:continue
                spots=[i for i in range(len(txt)-len(w)+1) if txt[i:i+len(w)]==w]
                if len(spots)!=1:continue
                i=spots[0]; pre=txt[max(0,i-4):i]; post=txt[i+len(w):i+len(w)+4]
                chunks=(pre,post) if arm=='split' else (pre+post,pre+post)
                for k,t in enumerate(chunks):
                    rr=ids(t,8);loc[n,j,axis*2+k,:len(rr)]=torch.tensor(rr)
    return (q,f,c,m,o,loc,p),y,v,z

class SideNet(Net):
    def __init__(self):
        super().__init__()
        self.rank[0]=nn.Linear(151,48)
    def forward(self,q,f,c,mask,o,toks,p):
        g=self.bag(q)[:,None,:].expand(-1,SLOTS,-1)
        l,r=self.bag(f).unbind(2);a,b,d,e=self.bag(toks).unbind(2)
        z=torch.cat((g,l,r,g*l,g*r,a,b,d,e,c,o,p),-1)
        return self.rank(z).masked_fill(~mask[:,:,None],-torch.inf)

def fit(a,pack0,natural,scope):
    items=pack0+natural;x,y,_,_=feature(items,a.arm);n0=len(pack0)
    torch.manual_seed(a.seed);rng=torch.Generator().manual_seed(a.seed+9120)
    net=SideNet();opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.01)
    cfg=dict(arm=a.arm,seed=a.seed,steps=STEPS,code=digest(Path(__file__)),scope=scope)
    a.out.parent.mkdir(parents=True,exist_ok=True);ck=a.out.with_name('resume.pt');begin=0
    if ck.exists():
        p=torch.load(ck,weights_only=True)
        if p['cfg']!=cfg:raise ValueError('checkpoint mismatch')
        net.load_state_dict(p['net']);opt.load_state_dict(p['opt']);rng.set_state(p['rng']);begin=p['step']
    for s in range(begin+1,STEPS+1):
        k=torch.cat((torch.randint(n0,(36,),generator=rng),torch.randint(n0,len(items),(12,),generator=rng)))
        loss=lossfn(net(*(v[k] for v in x)),y[k],'direct')
        if not torch.isfinite(loss):raise ValueError('nonfinite loss')
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        if s%65==0:save(ck,dict(cfg=cfg,step=s,net=net.state_dict(),opt=opt.state_dict(),rng=rng.get_state()))
    w=a.out.with_name('weights.pt');save(w,net.state_dict())
    atomic(a.out,dict(cfg=cfg,rows=len(items),parameters=sum(p.numel() for p in net.parameters()),
                      weights_sha=digest(w),checkpoint_sha=digest(ck)))

def evaluate(a,held,natural):
    result={}
    for arm in ('bag','split'):
        prepared=[(k,r,feature(r,arm)) for k,r in [('authored',held),('natural',natural)]]
        for seed in SEEDS:
            root=a.out.parent/f'v195-{arm}-{seed}'
            w=root/'weights.pt';r=read(root/'result.json')
            if digest(w)!=r['weights_sha'] or r['cfg']['arm']!=arm or r['cfg']['seed']!=seed:raise ValueError('changed weights')
            n=SideNet().eval();n.load_state_dict(torch.load(w,weights_only=True))
            with torch.inference_mode():
                result[f'{arm}-{seed}']={k:score(predict(n(*t),'direct'),y,v,z,rr) for k,rr,(t,y,v,z) in prepared}
    d=[result[f'split-{s}']['authored']['complete_groups']-result[f'bag-{s}']['authored']['complete_groups'] for s in SEEDS]
    n=[result[f'split-{s}']['natural']['answer']-result[f'bag-{s}']['natural']['answer'] for s in SEEDS]
    atomic(a.out,dict(results=result,group_deltas=d,natural_deltas=n,advance=min(d)>=10 and min(n)>=-3,
                      scope='Authored on disjoint DEV tables; original DEV wording separate. No outside review or official TEST.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--train-seal',type=Path,required=True);p.add_argument('--dev-seal',type=Path,required=True)
    p.add_argument('--mode',choices=('fit','eval'),required=True);p.add_argument('--arm',choices=('bag','split'));p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    if a.mode=='fit':
        data,nat,scope=pack(a.source)
        if json.loads(json.dumps(scope))!=read(a.train_seal) or not read(a.dev_seal)['admitted']:raise ValueError('scope not admitted')
        fit(a,data['fit'],nat['fit'],scope['result']['fit'])
    else:
        held,nat,scope=block(a.source)
        if scope!=read(a.dev_seal) or not scope['admitted']:raise ValueError('changed held seal')
        evaluate(a,held,nat)

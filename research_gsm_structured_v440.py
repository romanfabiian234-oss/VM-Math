"""Matched factorized vs complete legal plan likelihood on exact GSM TRAIN."""
import argparse,collections,random,time
from itertools import permutations,product
from pathlib import Path
import torch
from torch.nn import functional as F
from research_gsm_role_margin_v416 import Net,batch,calc,panels,atomic_json,journal

def generate(ns):
    rows=[];legal=[];values=[]
    for a,b,c in permutations(range(len(ns)),3):
        for u,w in product(range(4),repeat=2):
            m=calc(ns[a],u,ns[b]); value=None if m is None else calc(m,w,ns[c])
            rows.append((a,b,c,u,w))
            legal.append(value is not None);values.append(value)
    return rows,legal,values

def build(data):
    rows=[];masks=[];golds=[];vs=[]
    for _,gold,ns,answer in data:
        p,m,v=generate(ns);match=[]
        for (a,b,c,u,w) in p:
            aa,bb=sorted((a,b)) if u in (0,2) else (a,b)
            match.append((aa,bb,c,u,w)==tuple(gold))
        if not any(m) or not any(match):raise ValueError('expected legal orientation')
        if any(hit and x!=answer for hit,x in zip(match,v)):raise ValueError('gold plan mismatch')
        rows.append(torch.tensor(p).T);masks.append(torch.tensor(m));golds.append(torch.tensor(match));vs.append(v)
    L=max(r.shape[1] for r in rows)
    def pack(rs):return torch.stack([F.pad(r,(0,L-r.shape[-1])) for r in rs])
    return pack(rows),pack(masks),pack(golds),vs

def all_scores(p,o,picks):
    ptr=[p[:,k].gather(1,picks[:,k]) for k in range(3)]
    ops=[o[:,k].gather(1,picks[:,3+k]) for k in range(2)]
    return sum(ptr+ops)

def loss(arm,ptr,op,truth,lattice,m,g):
    if arm==0:return F.cross_entropy(ptr.flatten(0,1),truth[:,:3].flatten())+F.cross_entropy(op.flatten(0,1),truth[:,3:].flatten())
    z=all_scores(ptr,op,lattice)
    pool=z.masked_fill(~m,float('-inf'))
    gold=z.masked_fill(~g,float('-inf'))
    return (pool.logsumexp(1)-gold.logsumexp(1)).mean()

def val(net,data,v,lattice):
    net.eval()
    stats=collections.Counter()
    rows, masks, gold,_=lattice
    with torch.inference_mode():
        for i in range(0,len(data),32):
            ix=list(range(i,min(len(data),i+32)))
            x,pos,valid,truth,ns,ans=batch(data,v,ix)
            p,o=net(x,pos,valid)
            local=rows[ix]
            logits=all_scores(p,o,local).masked_fill(~masks[ix],float('-inf'))
            winner=logits.argmax(1).tolist()
            for j,w in enumerate(winner):
                ps=local[j,:,w].tolist()
                a,b,c,u,r=ps
                mid=calc(ns[j][a],u,ns[j][b])
                stats['n']+=1
                stats['exact_plan']+=bool(gold[ix[j],w])
                stats['exact_answer']+=calc(mid,r,ns[j][c])==ans[j]
                stats['operator_pair']+=ps[3:]==truth[j].tolist()[3:]
    net.train()
    return dict(stats)

def fit(T,D,H,v,seed,steps,progress):
    td,dd,hd=(build(a) for a in (T,D,H))
    torch.manual_seed(seed)
    net=[Net(len(v)+2),Net(len(v)+2)];net[1].load_state_dict(net[0].state_dict())
    opt=[torch.optim.AdamW(x.parameters(),lr=.001,weight_decay=.01) for x in net]
    rng=random.Random(4401+seed)
    best=[None,None]
    s=time.monotonic()
    for i in range(1,steps+1):
        ix=rng.choices(range(len(T)),k=24)
        x,p,valid,truth,_,_=batch(T,v,ix)
        latt,m,g=(z[ix] for z in td[:3])
        for arm,(n,o) in enumerate(zip(net,opt)):
            # Matched dropout randomness at the arm boundary.
            torch.manual_seed(4401+seed*steps+i)
            o.zero_grad(set_to_none=True)
            ptr,op=n(x,p,valid)
            z=loss(arm,ptr,op,truth,latt,m,g)
            if not torch.isfinite(z):raise ValueError('non-finite structured loss')
            z.backward();torch.nn.utils.clip_grad_norm_(n.parameters(),1.);o.step()
            if i%150==0 or i==steps:
                r=val(n,D,v,dd);key=(r['exact_plan'],r['operator_pair'],-i)
                if best[arm] is None or key>best[arm][0]:
                    best[arm]=(key,r,i,{k:x.detach().clone() for k,x in n.state_dict().items()})
        if i%150==0 or i==steps:
            journal(progress,'optimizer_progress',seed=seed,step=i,wall_s=time.monotonic()-s,
                    dev_best=[b[1] for b in best])
    rows=[]
    for arm,n in enumerate(net):
        _,d,i,model=best[arm];n.load_state_dict(model)
        rows.append(dict(arm=('factorized','structured')[arm],step=i,dev=d,diagnostic=val(n,H,v,hd)))
    return rows,time.monotonic()-s

def main():
    p=argparse.ArgumentParser()
    for k in ('train','test','out','progress'):p.add_argument('--'+k,required=True)
    p.add_argument('--threads',type=int,required=True);p.add_argument('--steps',type=int,default=2100)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    (T,D,H),v=panels(a.train,a.test)
    assert not Path(a.progress).exists(),"refuse overwrite progress"
    rows=[]
    journal(a.progress,'begin',T=len(T),D=len(D),H=len(H),steps=a.steps)
    for seed in (37,83):
        arms,wall=fit(T,D,H,v,seed,a.steps,a.progress)
        rows.append(dict(seed=seed,arms=arms,wall_s=wall))
        journal(a.progress,'seed_closed',data=rows[-1]);print(rows[-1],flush=True)
    atomic_json(a.out,dict(route='structured_legal_plan_likelihood',fit=len(T),development=len(D),
                            diagnostic=len(H),rows=rows,steps=a.steps))
if __name__=='__main__':main()

"""Matched trace-vs-semantic likelihood; legal classes and blind external evaluation."""
import argparse,collections,math,random,time
from pathlib import Path
import torch
from torch.nn import functional as F
from research_gsm_role_margin_v416 import Net,batch,panels,atomic_json,journal,TOKEN,OPS
from research_gsm_structured_v440 import generate,all_scores
from research_gsm_semantic_equiv_v441 import expression
from vm_asdiv_strict_two_step_evaluation import feasibility

def compile_rows(data):
    packs=[]; extras=[]
    for _,truth,ns,answer in data:
        plans,legal,values=generate(ns)
        target=expression(truth)
        keys=[expression(p) for p in plans]
        by=collections.Counter(keys[i] for i,ok in enumerate(legal) if ok)
        ids={k:i for i,k in enumerate(by)}
        t=[];e=[];idx=[];weights=[]
        for j,((a,b,c,u,v),k,valid) in enumerate(zip(plans,keys,legal)):
            if u in (0,2):a,b=sorted((a,b))
            match=(a,b,c,u,v)==truth
            assert not match or (valid and values[j]==answer)
            assert not (valid and k==target) or values[j]==answer
            t.append(match);e.append(valid and k==target);idx.append(ids.get(k,0))
            weights.append(-math.log(by[k]) if valid else 0.)
        assert any(t) and any(e)
        packs.append((torch.tensor(plans).T,torch.tensor(legal),torch.tensor(t),
                      torch.tensor(e),torch.tensor(idx),torch.tensor(weights)))
        extras.append((keys,values,target))
    L=max(rs[0].shape[-1] for rs in packs)
    padded=tuple(torch.stack([F.pad(w,(0,L-w.shape[-1])) for w in feature]) for feature in zip(*packs))
    return padded,extras

def collect(model,data,v,compiled,return_cases=False):
    packed,extra=compiled
    stats=collections.Counter();cases=[]
    model.eval()
    with torch.inference_mode():
        for lo in range(0,len(data),32):
            ix=list(range(lo,min(lo+32,len(data))))
            x,p,q,y,ns,answers=batch(data,v,ix)
            ptr,op=model(x,p,q)
            plans,mask,trace,equiv,groups,weight=(f[ix] for f in packed)
            z=all_scores(ptr,op,plans).masked_fill(~mask,float('-inf'))
            m=torch.amax(z,dim=1,keepdim=True)
            mexp=torch.exp(z-m+weight)
            logits=torch.zeros_like(z).scatter_add_(1,groups,mexp)
            winner=logits.argmax(1)
            w=z.masked_fill(groups!=winner[:,None],float('-inf')).argmax(1).tolist()
            for j,at in enumerate(w):
                assert mask[j,at]
                keys,vals,target=extra[ix[j]]
                tr=bool(trace[j,at]);eq=bool(equiv[j,at]);ar=vals[at]==answers[j]
                assert (not eq or keys[at]==target and ar) and (not tr or eq)
                stats.update({'n':1,'trace':tr,'semantic':eq,'answer':ar,
                    'numeric_collision':ar and not eq,'operators':plans[j,3:,at].tolist()==y[j].tolist()[3:]})
                if return_cases:cases.append((tr,eq,ar))
    model.train()
    return dict(stats),cases

def fit(train,dev,diagnostic,outside,v,seed,steps,progress):
    data=(train,dev,diagnostic,outside)
    T,D,H,O=(compile_rows(x) for x in data)
    torch.manual_seed(seed); nets=[Net(len(v)+2),Net(len(v)+2)]
    nets[1].load_state_dict(nets[0].state_dict())
    opt=[torch.optim.AdamW(x.parameters(),lr=.001,weight_decay=.01) for x in nets]
    r=random.Random(4431+seed); best=[None,None]
    start=time.monotonic()
    for i in range(1,steps+1):
        ix=r.choices(range(len(train)),k=24)
        x,p,ok,y,_,_=batch(train,v,ix)
        plans,legal,trace,equiv,_,weight=(f[ix] for f in T[0])
        for j,(n,o) in enumerate(zip(nets,opt)):
            torch.manual_seed(4431+seed*steps+i)
            o.zero_grad(set_to_none=True)
            p1,p2=n(x,p,ok)
            z=all_scores(p1,p2,plans)+weight
            full=z.masked_fill(~legal,float('-inf')).logsumexp(1)
            good=z.masked_fill(~(trace if j==0 else equiv),float('-inf')).logsumexp(1)
            loss=(full-good).mean()
            if not torch.isfinite(loss):raise ValueError('invalid likelihood')
            loss.backward();torch.nn.utils.clip_grad_norm_(n.parameters(),1.);o.step()
            if i%150==0 or i==steps:
                d,_=collect(n,dev,v,D);key=(d['semantic'],d['trace'],-i)
                if best[j] is None or key>best[j][0]:
                    best[j]=(key,d,i,{k:x.detach().clone() for k,x in n.state_dict().items()})
        if i%150==0 or i==steps:
            journal(progress,'optimizer_progress',seed=seed,step=i,dev=[q[1] for q in best],wall_s=time.monotonic()-start)
    res=[]; pairs=[]
    for j,n in enumerate(nets):
        _,d,i,sd=best[j];n.load_state_dict(sd)
        hh,hp=collect(n,diagnostic,v,H,True);oo,op=collect(n,outside,v,O,True)
        res.append(dict(arm=('trace_control','algebraic_positive_set')[j],step=i,dev=d,diagnostic=hh,outside=oo))
        pairs.append((hp,op))
    discord={}
    for source,k in [('diagnostic',0),('outside',1)]:
        cmp=list(zip(pairs[0][k],pairs[1][k]))
        discord[source]=dict(net_semantic_gain=sum(q[1]>p[1] for p,q in cmp),
                             net_semantic_loss=sum(q[1]<p[1] for p,q in cmp),
                             both_semantically_correct=sum(p[1] and q[1] for p,q in cmp))
    return dict(seed=seed,arms=res,discord=discord,fit_wall_s=time.monotonic()-start)

def main():
    p=argparse.ArgumentParser()
    for k in ('train','test','asdiv','out','progress'):p.add_argument('--'+k,required=True)
    p.add_argument('--threads',type=int,required=True);p.add_argument('--steps',type=int,default=900)
    a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    (T,D,H),v=panels(a.train,a.test)
    src,raw=feasibility(a.asdiv,a.train,a.test);outside=[]
    for row in raw:
        ts=tuple(TOKEN.findall(row['text'].lower().replace('’',"'")))
        vals=tuple(int(t) for t in ts if t.isascii() and t.isdigit())
        text=tuple('<n>' if t.isascii() and t.isdigit() else t for t in ts)
        aa,uu,bb,ww,cc=row['plan'];u,w=OPS.index(uu),OPS.index(ww)
        if u in (0,2):aa,bb=sorted((aa,bb))
        if len(vals)!=3 or tuple(int(row['text'][i:j]) for i,j in row['numeric_char_spans'])!=vals:
            raise ValueError("source token remapping did not preserve input")
        outside.append((text,(aa,bb,cc,u,w),vals,row['answer']))
    assert len(outside)==180 and not Path(a.progress).exists()
    rows=[]
    journal(a.progress,'begin',fit=len(T),dev=len(D),outside=len(outside),steps=a.steps)
    for seed in (37,83):
        r=fit(T,D,H,outside,v,seed,a.steps,a.progress)
        rows.append(r);journal(a.progress,'seed_closed',data=r)
        print(r,flush=True)
    atomic_json(a.out,dict(route='semantic_positive_set_vs_trace',rows=rows,fit=len(T),development=len(D),
        diagnostic=len(H),external_n=len(outside),source_sha=src['source_sha256'],steps=a.steps))
if __name__=='__main__':main()

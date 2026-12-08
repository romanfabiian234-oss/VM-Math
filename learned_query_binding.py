"""A query-conditioned neural pointer; surface equality is an optional input."""
import argparse
from collections import Counter
from hashlib import sha256
from fractions import Fraction as Q
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from binding_panel import panel,panel_hash,split_words
from learned_arithmetic_chain import save
from learned_trace_planner import choice
from train_factor_planner import encode_packed

MENTIONS=6
WINDOW=8
ALPHABET="abcdefghijklmnopqrstuvwxyz0123456789.?;"


def rows_batch(rows):
    raw=[(split_words(x.story),split_words(x.ask)) for x in rows]
    n=max(len(a)+len(b)+1 for a,b in raw)
    chars=np.zeros((len(rows),n,12),np.int64)
    distinct=np.zeros((len(rows),n),np.int64)
    query=np.zeros((len(rows),n),bool)
    pos=np.zeros((len(rows),MENTIONS),np.int64)
    valid=np.zeros((len(rows),MENTIONS),bool)
    target=np.asarray([(x.op,x.left,x.right) for x in rows],np.int64)
    for j,(a,b) in enumerate(raw):
        words=[".",*a,*b]
        ids={}
        for k,w in enumerate(words):
            distinct[j,k]=ids.setdefault(w,len(ids)+1)
            for c,t in enumerate(w[:12]):
                chars[j,k,c]=ALPHABET.index(t)+1
        query[j,1+len(a):1+len(a)+len(b)]=True
        ix=[k+1 for k,w in enumerate(a) if w.isdigit()]
        if not 2<=len(ix)<=MENTIONS:
            raise ValueError("unexpected number inventory")
        pos[j,:len(ix)]=ix
        valid[j,:len(ix)]=True
    return tuple(torch.from_numpy(x) for x in (chars,distinct,query,pos,valid,target))


class BindingNet(nn.Module):
    def __init__(self,identity,d=72):
        super().__init__()
        self.identity=identity
        self.char=nn.Embedding(len(ALPHABET)+1,20,padding_idx=0)
        self.proj=nn.Linear(60,d)
        self.enc=nn.GRU(d,d//2,batch_first=True,bidirectional=True)
        self.query_flag=nn.Parameter(torch.zeros(d))
        self.mark=nn.Parameter(torch.zeros(d))
        self.near_key=nn.Linear(d,40,bias=False)
        self.ask_key=nn.Linear(d,40,bias=False)
        self.echo=nn.Parameter(torch.zeros(1))
        self.role=nn.Linear(d,1)
        self.join=nn.Sequential(nn.Linear(3*d,d),nn.GELU(),nn.Linear(d,d))
        self.op=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,3))
        self.left=nn.Linear(2*d,d)
        self.right=nn.Linear(3*d,d)

    def forward(self,chars,raw,query,pos,visible):
        b=torch.arange(len(raw),device=raw.device)[:,None]
        lex=self.char(chars)
        alive=chars.ne(0).sum(-1,keepdim=True).clamp_min(1)
        tail=(alive-1).expand(-1,-1,20)[:,:,None,:]
        end=lex.gather(2,tail).squeeze(2)
        text=self.proj(torch.cat((lex[:,:,0],end,lex.sum(2)/alive),-1))
        flags=torch.zeros_like(raw)
        flags[b.expand_as(pos)[visible],pos[visible]]=1
        states,pool=encode_packed(self.enc,text+self.query_flag*query[:,:,None]+self.mark*flags[:,:,None],raw)
        offsets=torch.arange(-WINDOW,WINDOW+1,device=raw.device)
        near=pos[:,:,None]+offsets
        safe=near.clamp(0,raw.shape[1]-1)
        local=states[b[:,:,None],safe]
        keys=self.near_key(local)
        q=self.ask_key(states)
        comparisons=torch.einsum("bmwd,bkd->bmwk",keys,q)/40**.5
        if self.identity:
            rep=(raw[b[:,:,None],safe][:,:,:,None]==raw[:,None,None,:])
            comparisons=comparisons+rep*self.echo
        comparisons=comparisons.masked_fill(~query[:,None,None,:],-1e4)
        choice_q=comparisons.softmax(-1)
        read=torch.einsum("bmwk,bkd->bmwd",choice_q,states)
        local_weights=self.role(local).squeeze(-1).masked_fill(
            (near!=safe)|(raw[b[:,:,None],safe]==0),-1e4)
        combined=(read*local_weights.softmax(-1)[:,:,:,None]).sum(2)
        here=states[b,pos]
        ask=(states*query[:,:,None]).sum(1)/query.sum(1,keepdim=True).clamp_min(1)
        contextual=self.join(torch.cat((here,combined,ask[:,None].expand_as(here)),-1))
        h=torch.cat((pool,ask),-1)
        u=torch.einsum("bd,bmd->bm",self.left(h),contextual)/contextual.shape[-1]**.5
        u=u.masked_fill(~visible,-1e4)
        selected=torch.einsum("bm,bmd->bd",choice(u),contextual)
        v=torch.einsum("bd,bmd->bm",self.right(torch.cat((h,selected),-1)),contextual)/contextual.shape[-1]**.5
        v=v.masked_fill(~visible,-1e4)
        return self.heads(h,u,v,selected,contextual)

    def heads(self,h,u,v,selected,contextual):
        return self.op(h),u,v


class ContextualBinding(BindingNet):
    """Predict the operation after resolving the two proposed quantities."""
    def __init__(self,linked,d=72):
        super().__init__(False,d=d)
        self.linked=linked
        self.local_operator=nn.Sequential(nn.Linear(4*d,d),nn.GELU(),nn.Linear(d,3))
        nn.init.zeros_(self.local_operator[-1].weight)
        nn.init.zeros_(self.local_operator[-1].bias)

    def heads(self,h,u,v,selected,contextual):
        out=self.op(h)
        if self.linked:
            other=torch.einsum("bm,bmd->bd",choice(v),contextual)
            out=out+self.local_operator(torch.cat((h,selected,other),-1))
        return out,u,v


@torch.no_grad()
def test(net,data,core,division):
    from batched_neural_math import step_all
    counts=Counter(pairs=len(data),rows=2*len(data))
    by_family={f:Counter() for f in ("transfer","holdings")}
    for k in range(0,len(data),24):
        rows=[r for p in data[k:k+24] for r in p]
        batch=rows_batch(rows)
        gold=batch[-1]
        pred=torch.stack([z.argmax(-1) for z in net(*batch[:-1])],-1)
        hit=(gold==pred)
        # Permit swapped arguments only for the commutative operations.
        swapped=(gold[:,1:]==pred[:,1:].flip(-1)).all(-1)&(gold[:,0]!=1)
        pointed=hit[:,1:].all(-1)|swapped
        full=hit[:,0]&pointed
        program=[]
        for row,(op,l,r) in zip(rows,pred.tolist(),strict=True):
            values=[Q(w) for w in split_words(row.story) if w.isdigit()]
            program.append((op,values[l],values[r]))
        values=step_all(core,division,program)
        good=[v==row.answer for v,row in zip(values,rows,strict=True)]
        counts.update(op=int(hit[:,0].sum()),both_operands=int(pointed.sum()),exact=int(full.sum()),
                      both=int((full[::2]&full[1::2]).sum()),
                      final_answers=sum(good),final_both=sum(x and y for x,y in zip(good[::2],good[1::2],strict=True)),
                      neural_arithmetic_refused=sum(v is None for v in values))
        for j,(x,y) in enumerate(zip(rows[::2],rows[1::2],strict=True)):
            assert x.family==y.family
            ix=2*j
            by_family[x.family].update(pairs=1,exact_both=int(full[ix]&full[ix+1]),num_both=int(good[ix] and good[ix+1]),
                                        op=int(hit[ix:ix+2,0].sum()),both_operands=int(pointed[ix:ix+2].sum()))
    return dict(**counts,by_family=by_family)


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    fit=panel(475129,4600,diverse=a.operation_from_operands is not None)
    held={k:panel(v,480,**opt) for k,v,opt in (
         ("seen_style_new_problems",612079,{}),
         ("new_names",612079,dict(fresh_names=True)),
         ("new_phrasing",612079,dict(fresh_phrases=True)),
         ("both_shifts",612079,dict(fresh_names=True,fresh_phrases=True)))}
    fit_bodies={p[0].story for p in fit}
    if any(fit_bodies.intersection(p[0].story for p in h) for h in held.values()):
        raise ValueError("unseen panel contains a training story")
    net=(BindingNet(a.identity=="surface") if a.operation_from_operands is None
         else ContextualBinding(a.operation_from_operands=="enabled"))
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    cfg=dict(identity=a.identity,seed=a.seed,version=1,batch=a.batch,panel=panel_hash(fit))
    if a.operation_from_operands is not None:
        cfg.update(study="operation_from_operands",operation_from_operands=a.operation_from_operands,diverse_training=True)
    a.out.mkdir(exist_ok=True,parents=True)
    p=a.out/"resume.pt"
    step=0
    hist=[]
    if a.resume:
        ck=torch.load(p,weights_only=True,map_location="cpu")
        if ck["contract"]!=cfg or ck["step"]>=a.steps:
            raise ValueError("mismatched checkpoint")
        net.load_state_dict(ck["model"],strict=True)
        opt.load_state_dict(ck["optimizer"])
        step,hist=ck["step"],ck["history"]
    elif p.exists():
        raise FileExistsError(p)
    wall,cpu=time.perf_counter(),time.process_time()
    for j in range(step+1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([60101,a.seed,j]))
        batch=rows_batch([row for i in rng.integers(0,len(fit),a.batch//2) for row in fit[i]])
        target=batch[-1]
        logits=net(*batch[:-1])
        loss=sum(F.cross_entropy(z,target[:,i]) for i,z in enumerate(logits))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if j%100==0 or j==a.steps:
            rec=dict(step=j,loss=float(loss.detach()),echo=float(net.echo.detach()))
            hist.append(rec)
            save(p,dict(step=j,contract=cfg,model=net.state_dict(),optimizer=opt.state_dict(),history=hist))
            print(json.dumps(rec),flush=True)
    spent,cycles=time.perf_counter()-wall,time.process_time()-cpu
    from audit_neural_plan_execution import arithmetic
    from learned_division_selector import Ranker
    core=arithmetic(a.arithmetic)
    division=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("mismatched neural arithmetic components")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    net.eval()
    m={k:dict(panel_sha256=panel_hash(v),**test(net,v,core,division)) for k,v in held.items()}
    destination=a.out/"weights.npz"
    np.savez_compressed(destination,**{k:t.detach().numpy() for k,t in net.state_dict().items()},
                        metadata=np.asarray(json.dumps(cfg,sort_keys=True)),vocab=np.asarray(list(ALPHABET)))
    result=dict(config=cfg,steps=a.steps,start_step=step,parameters=sum(t.numel() for t in net.parameters()),
                wall_seconds=spent,cpu_seconds=cycles,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                metrics=m,weights_sha256=sha256(destination.read_bytes()).hexdigest(),history=hist)
    (a.out/"result.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--identity",choices=("none","surface"),required=True)
    p.add_argument("--steps",type=int,default=1400)
    p.add_argument("--operation-from-operands",choices=("disabled","enabled"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=37)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    a=p.parse_args()
    if not 8<=a.batch<=64 or a.batch%2 or not 1<=a.steps<=5000 or not 1<=a.threads<=4:
        p.error("invalid controlled local budget")
    if a.operation_from_operands is not None and a.identity!="none":
        p.error("operation comparison fixes surface signal off")
    run(a)

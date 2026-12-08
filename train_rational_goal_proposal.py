"""Learn which first instruction to try in an exact two-step rational search."""
import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import combinations,permutations
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_dmath_integer_router import load_backend
from four_op_register_runtime import execute
from learned_arithmetic_chain import save
from portable_optimizer import public_model
from train_four_op_register import Gate4
from train_signed_register_route import arrays,bits

WIDTH=16
STEPS=620
OPS=tuple((op,l,r) for op in range(4) for l,r in
          (combinations(range(3),2) if op in (0,2) else permutations(range(3),2)))
TAIL=tuple((op,l,r) for op in range(4) for i in range(3) for l,r in
           ([(3,i)] if op in (0,2) else [(3,i),(i,3)]))
BUDGET=4


def fits(v):
    return max(abs(v.numerator).bit_length(),v.denominator.bit_length())<=WIDTH


def oracle(v,p):
    op,a,b=p;x,y=v[a],v[b]
    if op==3 and y==0:return None
    z=x+y if op==0 else x-y if op==1 else x*y if op==2 else x/y
    return z if fits(z) else None


def target_map(v):
    early=[oracle(v,p) for p in OPS]; direct=set(v)|set(early)|{Fraction(0)}
    goals=defaultdict(set)
    for i,mid in enumerate(early):
        if mid is None:continue
        r=v+(mid,)
        for t in TAIL:
            result=oracle(r,t)
            if result is not None and result not in direct:goals[result].add(i)
    return goals


def tasks(seed,size,high,max_orig,exclusions):
    rng=Random(seed);out=[];seen=set(exclusions)
    while len(out)<size:
        v=tuple(Fraction(rng.randint(-high,high),rng.randint(1,high)) for _ in range(3))
        key=tuple(map(str,v))
        if key in seen or len(set(v))!=3 or any(x==0 for x in v):
            continue
        if max_orig and all(max(abs(x.numerator),x.denominator)<=max_orig for x in v):continue
        g=target_map(v)
        if not g:continue
        # Require more than direct copying; retain ambiguous feasible plans as positives.
        gk=sorted(g)
        t=rng.choice(gk)
        out.append((v,t,tuple(sorted(g[t]))))
        seen.add(key)
    return out


def data():
    train=tasks(181971,1400,9,0,set())
    exclusion={tuple(map(str,p[0])) for p in train}
    hold={"familiar":tasks(181972,192,9,0,exclusion),
          "wider":tasks(181973,192,31,9,exclusion),
          "sealed_exec":tasks(181974,36,31,9,exclusion)}
    return train,hold


def signature(rows):
    def h(z):return sha256(json.dumps(z,default=str,separators=(",",":")).encode()).hexdigest()
    return dict(n=len(rows),inputs=h([(v,t) for v,t,_ in rows]),labels=h([a for _,_,a in rows]))


def encode(v):
    return [int(v<0),*bits(abs(v.numerator),WIDTH),*bits(v.denominator,WIDTH)]


def pack(rows):
    features=torch.tensor([[encode(x) for x in (*v,t)] for v,t,_ in rows],dtype=torch.float32)
    labels=torch.tensor([[i in y for i in range(len(OPS))] for _,_,y in rows],dtype=torch.bool)
    return features,labels


class Proposal(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.qty=nn.Sequential(nn.Linear(2*WIDTH+1,48),nn.GELU(),nn.Linear(48,24),nn.GELU())
        self.op=nn.Embedding(4,12)
        self.rank=nn.Sequential(nn.Linear(108,48),nn.GELU(),nn.Linear(48,1))
        self.register_buffer("lhs",torch.tensor([l for _,l,r in OPS]),persistent=False)
        self.register_buffer("rhs",torch.tensor([r for _,l,r in OPS]),persistent=False)
        self.register_buffer("code",torch.tensor([z for z,_,_ in OPS]),persistent=False)

    def forward(self,x):
        v=self.qty(x);ctx=v[:,:3].mean(1)
        g=v[:,3] if self.arm=="target" else v[:,3]*0.
        k=len(OPS)
        return self.rank(torch.cat((v[:,self.lhs],v[:,self.rhs],
            ctx[:,None,:].expand(-1,k,-1),g[:,None,:].expand(-1,k,-1),
            self.op(self.code)[None].expand(len(x),-1,-1)),-1)).squeeze(-1)


@torch.inference_mode()
def rank(m,b):
    x,y=pack(b);order=m(x).argsort(dim=1,descending=True,stable=True)
    return order,y


def recall(order,y):
    ok=y.gather(1,order)
    return dict(top1=int(ok[:,0].sum()),top4=int(ok[:,:BUDGET].any(1).sum()),
        top8=int(ok[:,:8].any(1).sum()),n=len(y),mean_first_rank=float((ok.float().argmax(1)+1).float().mean()))


def actual(rows,ranks,backend,route):
    plans=[];goal=[]
    for (v,z,_),order in zip(rows,ranks):
        f=tuple((int(x<0),abs(x.numerator),x.denominator) for x in v)
        for move in order[:BUDGET]:
            for end in TAIL:
                plans.append((f,(OPS[int(move)],end)))
                goal.append((int(z<0),bits(abs(z.numerator),WIDTH),bits(z.denominator,WIDTH)))
    t=perf_counter()
    s,n,d,k,*_=execute(*arrays(WIDTH,plans),backend,route,trace=False)
    seconds=perf_counter()-t
    yes=(k==1)&(s==np.asarray([x[0] for x in goal]))&(n==np.asarray([x[1] for x in goal])).all(1)&(d==np.asarray([x[2] for x in goal])).all(1)
    grouped=yes.reshape(len(rows),BUDGET*len(TAIL))
    return dict(n=len(rows),found=int(grouped.any(1).sum()),plans_evaluated=len(plans),
                max_per_search=BUDGET*len(TAIL),exhaustive_plan_count_per_search=len(OPS)*len(TAIL),
                rejected_plans=int(np.count_nonzero(k!=1)),wall_seconds=seconds)


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    backend=load_backend(a.stack,a.seed)
    p=a.stack/f"neural-four-op-register-v1-{a.seed}-step380.npz"
    state,meta=public_model(p)
    gate=Gate4().eval();gate.load_state_dict(state)
    backend_match={k:sha256((a.stack/k).read_bytes()).hexdigest() for k in meta["backend_weights"]}
    if meta["seed"]!=a.seed or backend_match!=meta["backend_weights"]:raise ValueError("incompatible arithmetic stack")
    route=gate.compiled()
    start,sets=data()
    model=Proposal(a.arm);opt=torch.optim.AdamW(model.parameters(),lr=.002)
    cfg=dict(version=1,seed=a.seed,arm=a.arm,steps=STEPS,params=sum(p.numel() for p in model.parameters()),
             train_seal=signature(start),init_sha256=sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest(),
             exact_backend_sha256=sha256(p.read_bytes()).hexdigest())
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";old=0;hist=[]
    if a.resume:
        d=torch.load(cp,weights_only=True,map_location="cpu")
        if d["contract"]!=cfg or not 1<=d["step"]<=STEPS:raise ValueError("not the same pilot")
        model.load_state_dict(d["model"]);opt.load_state_dict(d["optimizer"]);old=d["step"];hist=d["history"]
    elif cp.exists():raise FileExistsError(cp)
    x,y=pack(start);t,c=perf_counter(),process_time()
    for step in range(old+1,STEPS+1):
        ids=np.random.default_rng(np.random.SeedSequence([181980,a.seed,step])).integers(0,len(start),size=64)
        scores=model(x[ids]);ok=y[ids]
        loss=(torch.logsumexp(scores,dim=1)-torch.logsumexp(scores.masked_fill(~ok,-1e5),dim=1)).mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if step%62==0:
            hist.append(dict(step=step,loss=float(loss.detach())))
            save(cp,dict(step=step,model=model.state_dict(),optimizer=opt.state_dict(),contract=cfg,history=hist))
    m=model.eval();rs={};best=None;actual_np=None
    for k,d in sets.items():
        ranks,rights=rank(m,d)
        arb=torch.arange(len(OPS)).expand(len(d),-1)
        rng=np.random.default_rng(181984)
        fixed=torch.tensor(np.stack([rng.permutation(len(OPS)) for _ in d]))
        rs[k]=dict(model=recall(ranks,rights),fixed=recall(arb,rights),constant_seed_shuffle=recall(fixed,rights),
                   seal=signature(d))
        if k=="sealed_exec":best=ranks.numpy();actual_np=fixed.numpy()
    examples=sets["sealed_exec"]
    replay=dict(model=actual(examples,best,backend,route),equal_budget_shuffled=actual(examples,actual_np,backend,route))
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in m.state_dict().items()})
    tmp.replace(w)
    o=dict(config=cfg,results=rs,executions=replay,history=hist,weights_sha256=sha256(w.read_bytes()).hexdigest(),
           wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(o,indent=2,allow_nan=False)+"\n");tmp.replace(a.out/"result.json")
    print(json.dumps(o,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--arm",choices=("target","no_target"))
    p.add_argument("--stack",type=Path);p.add_argument("--out",type=Path);p.add_argument("--threads",type=int,default=2)
    p.add_argument("--resume",action="store_true");p.add_argument("--print-seals",action="store_true")
    a=p.parse_args()
    if a.print_seals:
        train,d=data();print(json.dumps({"fit":signature(train),**{k:signature(v) for k,v in d.items()}},indent=2))
    elif None in (a.seed,a.arm,a.stack,a.out):p.error("seed, arm, stack and out needed")
    else:run(a)

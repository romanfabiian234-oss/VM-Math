"""Matched readouts for strict comparison with counterfactual table quartets."""
import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save

ALPHA = 12
N = ALPHA ** 2
LEFT, RIGHT, FIELD, GT, LT = range(N, N + 5)
ORDERS = tuple(permutations(range(4)))
FIT = tuple(v for j, v in enumerate(ORDERS) if j % 3 != 0)
HOLD = tuple(v for j, v in enumerate(ORDERS) if j % 3 == 0)
SEEDS = (37, 83)
STEPS = 950


def render(r, c, p, dirs, orders):
    i = np.arange(len(p))
    ns = np.stack((r[i,p[:,0]], r[i,p[:,1]], c[i,p[:,2]], np.where(dirs,GT,LT)), axis=1)
    blocks = np.stack((np.tile([LEFT,RIGHT,FIELD,N+5],(len(p),1)),ns),axis=2)
    return blocks[i[:,None],orders].reshape(len(p),8)


def draw(seed, count, rows, cols, new, orders, tie=False):
    rng = np.random.default_rng(seed)
    domain = np.asarray([i for i in range(N) if (i % 5 == 0) == new])
    r, c, p = [], [], []
    for _ in range(count):
        names = rng.choice(domain, rows+cols, replace=False)
        r.append(names[:rows]); c.append(names[rows:])
        p.append([*rng.choice(rows,2,replace=False),rng.integers(cols)])
    r, c, p = map(np.asarray,(r,c,p))
    x = rng.normal(0,1,(count,rows,cols)).astype(np.float32)
    i = np.arange(count)
    if tie:
        x[i,p[:,1],p[:,2]] = x[i,p[:,0],p[:,2]]
    elif np.any(x[i,p[:,1],p[:,2]] == x[i,p[:,0],p[:,2]]):
        raise ValueError("untied panel has a tie")
    dirs = rng.integers(2,size=count)
    order = np.asarray(orders)[rng.integers(len(orders),size=count)]
    return r,c,x,p,dirs,order


def assemble(raw, swap_q=False, flip=False, values_swap=False):
    r,c,x,p,dirs,order = raw
    if values_swap:
        x=x.copy()
        i=np.arange(len(p))
        a,b=(i,p[:,0],p[:,2]),(i,p[:,1],p[:,2])
        x[a],x[b]=x[b].copy(),x[a].copy()
    if swap_q:
        p=p[:,[1,0,2]]
    if flip:
        dirs=1-dirs
    q=render(r,c,p,dirs,order)
    i=np.arange(len(p))
    a,b=x[i,p[:,0],p[:,2]],x[i,p[:,1],p[:,2]]
    y=np.where(dirs,a>b,a<b)
    return tuple(torch.from_numpy(v.copy()) for v in (r,c,x,q,y,p,dirs))


class Compare(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm=arm
        self.a=nn.Embedding(ALPHA,20)
        self.b=nn.Embedding(ALPHA,20)
        self.marker=nn.Embedding(6,40)
        self.read=nn.GRU(40,48,batch_first=True)
        self.roles=nn.ModuleList(nn.Linear(48,40) for _ in range(3))
        self.operator=nn.Linear(48,1)
        self.vote=nn.Sequential(nn.Linear(3,40),nn.GELU(),nn.Linear(40,1))

    def names(self,v):
        return torch.cat((self.a(v//ALPHA),self.b(v%ALPHA)),-1)

    def readout(self,a,b,op):
        def logits(x,y,d):
            return self.vote(torch.stack((x,y,d),-1)).flatten()
        if self.arm=="free":
            return logits(a,b,op)
        weight=op.tanh()
        return weight * (logits(a,b,op.abs()) - logits(b,a,op.abs()))

    def forward(self,r,c,x,q):
        z=torch.where(q.lt(N)[...,None],self.names(q.clamp_max(N-1)),self.marker((q-N).clamp(0,5)))
        states,h=self.read(z)
        global_state=h.squeeze(0)
        local_state=(states+self.read(z.flip(1))[0].flip(1))*.5
        def bind(ids,projection):
            scores=(projection(local_state)*z).sum(-1)/40**.5
            valid=ids[:,:,None].eq(q[:,None,:]) & q.lt(N)[:,None,:]
            return scores[:,None,:].masked_fill(~valid,-24).logsumexp(-1)
        l,d,k=(bind(axis,head) for axis,head in zip((r,r,c),self.roles))
        op=self.operator(global_state).flatten()
        col=(x*k.softmax(1)[:,None,:]).sum(-1)
        a=(col*l.softmax(1)).sum(-1); b=(col*d.softmax(1)).sum(-1)
        return self.readout(a,b,op),(l,d,k),op


def seal():
    out={}
    for name,seed,new,orders,tie in (
        ("familiar", 810603,False,FIT,False),
        ("held", 820103,True,HOLD,False),
        ("held_ties", 820221,True,HOLD,True),
    ):
        raw=draw(seed,512,8 if new else 4,5 if new else 3,new,orders,tie)
        panels=tuple(assemble(raw,*flags) for flags in ((0,0,0),(0,1,0),(1,0,0),(1,1,0),(0,0,1)))
        h=lambda a:sha256(b"".join(t.numpy().tobytes() for t in a)).hexdigest()
        assert all(torch.equal(panels[0][4] ^ panels[j][4],torch.full_like(panels[0][4], j in (1,2,4) and not tie)) for j in range(1,5))
        out[name]=(panels,dict(inputs=h(t for p in panels for t in p[:4]),
                               labels=h(t for p in panels for t in p[4:]),n=512))
    return out


@torch.inference_mode()
def evaluate(model, panels):
    guesses=[]; correct=[]; roles=[]; directions=[]; oracle=[]; diagnostic_hard=[]
    for r,c,x,q,y,p,dirs in panels:
        z, loc, op = model(r,c,x,q)
        i=torch.arange(len(y))
        at=torch.stack([score.argmax(1) for score in loc],1)
        loc_ok=at.eq(p).all(1)
        a,b=x[i,p[:,0],p[:,2]],x[i,p[:,1],p[:,2]]
        ah,bh=x[i,at[:,0],at[:,2]],x[i,at[:,1],at[:,2]]
        g=z.gt(0); guesses.append(g); correct.append(g.eq(y));roles.append(loc_ok)
        directions.append(op.gt(0).eq(dirs.bool()))
        oracle.append(model.readout(a,b,op).gt(0).eq(y))
        diagnostic_hard.append(torch.where(op.gt(0),ah>bh,ah<bh).eq(y))
    hit=lambda cases:int(torch.stack(cases).all(0).sum())
    return dict(n=len(guesses[0]),base=hit(correct[:1]),all_four=hit(correct[:4]),
        op_flip_pair=hit(correct[:2]),row_query_flip_pair=hit([correct[0],correct[2]]),
        values_flip_pair=hit([correct[0],correct[4]]),roles_four=hit(roles[:4]),
        direction_four=hit(directions[:4]),oracle_values_four=hit(oracle[:4]),
        hard_comparator_four=hit(diagnostic_hard[:4]),all_true_anchor_labels=int(panels[0][4].sum()),
        all_four_right_given_roles=hit(correct[:4]+roles[:4]),
        op_flip_without_correctness=int(guesses[0].ne(guesses[1]).sum()),
        wrong_strict_tied_guesses=int(torch.stack(guesses[:4]).sum()) if not panels[0][4].any() and not panels[1][4].any() else None)


def run(cfg):
    torch.set_num_threads(cfg.threads);torch.set_num_interop_threads(1)
    torch.manual_seed(cfg.seed)
    m=Compare(cfg.arm); opt=torch.optim.AdamW(m.parameters(),lr=.002)
    contract=dict(version=1,seed=cfg.seed,arm=cfg.arm,steps=STEPS,params=sum(p.numel() for p in m.parameters()),
                  initial_tensor_sha256=sha256(b"".join(p.detach().numpy().tobytes() for p in m.parameters())).hexdigest())
    cfg.out.mkdir(parents=True,exist_ok=True)
    cp=cfg.out/"resume.pt";start=0;history=[]
    if cfg.resume:
        ck=torch.load(cp,weights_only=True,map_location="cpu")
        if ck["contract"]!=contract or not 1<=ck["step"]<=STEPS:raise ValueError("wrong checkpoint")
        m.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]);start=ck["step"];history=ck["history"]
    elif cp.exists():
        raise FileExistsError(cp)
    t,cpu=perf_counter(),process_time()
    for step in range(start+1,STEPS+1):
        d=draw(np.random.SeedSequence([294721,cfg.seed,step]),64,4,3,False,FIT)
        r,c,x,q,y,p,dirs=assemble(d)
        z,loc,op=m(r,c,x,q)
        where=sum(F.cross_entropy(v,p[:,i]) for i,v in enumerate(loc))/3
        loss=F.binary_cross_entropy_with_logits(z,y.float())+.30*where+.30*F.binary_cross_entropy_with_logits(op,dirs.float())
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if step%95==0:
            history.append(dict(step=step,loss=float(loss.detach()),row_col_loss=float(where.detach())))
            save(cp,dict(step=step,model=m.state_dict(),optimizer=opt.state_dict(),contract=contract,history=history))
    results={k:evaluate(m.eval(),groups)|{"seal":h} for k,(groups,h) in seal().items()}
    w=cfg.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(contract,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in m.state_dict().items()})
    tmp.replace(w)
    record=dict(config=contract,results=results,history=history,weights_sha256=sha256(w.read_bytes()).hexdigest(),
                wall_seconds=perf_counter()-t,cpu_seconds=process_time()-cpu)
    tmp=cfg.out/"result.tmp";tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n");tmp.replace(cfg.out/"result.json")
    print(json.dumps(record,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=("free","factor"))
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--out",type=Path)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--print-seal",action="store_true")
    args=p.parse_args()
    if args.print_seal:
        print(json.dumps({k:h for k,(_,h) in seal().items()},indent=2))
    elif None in (args.arm,args.seed,args.out):
        p.error("arm, seed and out are required for fit")
    else:
        run(args)

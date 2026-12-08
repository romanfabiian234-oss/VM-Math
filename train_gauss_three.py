"""Train two matched local pivot policies, then audit entire certified rational traces."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations,product
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as TF

from audit_adaptive_rational_input import fits,load_stack
from audit_learned_rational_input import hash_doc
from learned_arithmetic_chain import save
from learned_gauss_three import UNIQUE,NONE,RANK_ONE,RANK_TWO,PLANE,gauss
from train_discrete_gcd import decode
from train_signed_register_route import bits

STEP=520


class GaussGates(nn.Module):
    def __init__(self):
        super().__init__()
        self.pivot=nn.Sequential(nn.Linear(6,32),nn.GELU(),nn.Linear(32,4))
        self.status=nn.Sequential(nn.Linear(5,20),nn.GELU(),nn.Linear(20,5))

    @staticmethod
    def inputs(arm):
        xy=list(product(range(2),repeat=6))
        s=list(product(range(4),range(2)))
        f=lambda v: next((i for i in range(3) if v[i] and v[i+3]),next((i for i in range(3) if v[i]),3))
        y=[f(v) if arm=="unit_first" else next((i for i in range(3) if v[i]),3) for v in xy]
        z=[NONE if b else (PLANE,RANK_ONE,RANK_TWO,UNIQUE)[r] for r,b in s]
        status=[([int(r==i) for i in range(4)]+[b]) for r,b in s]
        return torch.tensor(xy,dtype=torch.float32),torch.tensor(status,dtype=torch.float32),torch.tensor(y),torch.tensor(z)

    @torch.inference_mode()
    def compiled(self):
        p,s,_,_=self.inputs('unit_first')
        return self.pivot(p).argmax(1).numpy().astype(np.uint8).reshape((2,)*6),self.status(s).argmax(1).numpy().astype(np.uint8).reshape(4,2)


def determinant(a):
    if len(a)==1:return a[0][0]
    return sum(((-1)**j)*v*determinant(tuple(tuple(q for i,q in enumerate(r) if i!=j) for r in a[1:]))
               for j,v in enumerate(a[0]))


def matrix_rank(rows,width):
    for k in (3,2,1):
        for rr in combinations(range(3),k):
            for cc in combinations(range(width),k):
                if determinant(tuple(tuple(rows[i][j] for j in cc) for i in rr)):return k
    return 0


def key(a,w,arm):
    the=tuple(tuple(row) for row in a);a=[list(r) for r in a];journal=[];piv=[];calls=0;rank=0
    def snap(c,k,r):
        journal.append((c,k,r,tuple(tuple(z) for z in a)))
    def out(status,f=None,wit=None,final=None):
        return (status,piv,journal,f,final,wit,calls)
    for c in range(3):
        active=[j for j in range(rank,3) if a[j][c]]
        row=next((j for j in active if abs(a[j][c])==1),active[0] if active else 3) if arm=="unit_first" else (active[0] if active else 3)
        piv.append((c,row))
        if row==3:continue
        if row!=rank:a[row],a[rank]=a[rank],a[row];snap(c,"swap",row)
        pv=a[rank][c]
        if pv!=1:
            q=[v/pv for v in a[rank]];calls+=4
            bad=next((i for i,u in enumerate(q) if not fits(u,w)),None)
            if bad is not None:return out("overflow",(c,"normalize",rank,bad,0))
            a[rank]=q;snap(c,"normalize",rank)
        for r in range(3):
            if r==rank or a[r][c]==0:continue
            q=[];err=[]
            for j,x in enumerate(a[r]):
                v=a[r][c]*a[rank][j];calls+=1
                if not fits(v,w):err.append((j,0));continue
                y=x-v;calls+=1
                if not fits(y,w):err.append((j,1));continue
                q.append(y)
            if err:return out("overflow",(c,"eliminate",r,*min(err)))
            a[r]=q;snap(c,"eliminate",r)
        rank+=1
    z=next((j for j,r in enumerate(a) if not any(r[:3]) and r[3]),None)
    ra,rb=matrix_rank(the,3),matrix_rank(the,4)
    assert ra==rank and (z is not None)==(rb!=ra)
    if z is None:
        used=[i for i,j in piv if j!=3]
        u=[F(0)]*3
        for i,j in enumerate(used):u[j]=a[i][3]
        assert all(sum(x*y for x,y in zip(row,u))==row[3] for row in the)
        for j in set(range(3))-set(used):
            v=[F(0)]*3;v[j]=F(1)
            for i,k in enumerate(used):v[k]=-a[i][j]
            assert all(not sum(x*y for x,y in zip(row,v)) for row in the)
    return out((PLANE,RANK_ONE,RANK_TWO,UNIQUE)[rank] if z is None else NONE,wit=z,final=tuple(tuple(v) for v in a))


def data():
    rng=Random(70666773);rows=[]
    def add(tag,w,v):
        q=tuple(tuple(F(z) for z in row) for row in v)
        assert all(fits(z,w) for row in q for z in row)
        rows.append((tag,w,q))
    for i in range(48):
        a=(rng.choice((-1,1))*rng.randint(7,34),rng.randint(-12,12),rng.randint(-13,13))
        b=(rng.choice((-1,1)),rng.randint(-12,12),rng.randint(-12,12))
        c=(rng.randint(-13,13),rng.randint(-12,12),rng.randint(-15,15))
        if not determinant((a,b,c)):c=(c[0],c[1],c[2]+1)
        ans=(rng.randint(-3,3),rng.randint(-4,4),rng.randint(-3,3))
        mat=tuple(z+(sum(m*n for m,n in zip(z,ans)),) for z in (a,b,c))
        if i%2:mat=(mat[0],mat[2],mat[1])
        add("pivot_competition",8,mat)
    for i in range(24):
        if i%4==0:
            a=(0,0,0);b=(0,0,0);c=(0,0,0);rhs=(0,0,i%3)
        else:
            a=(0,2,1) if i%2 else (1,3,-2)
            b=(0,4,2) if i%2 else (1,-4,1)
            c=tuple(x-y for x,y in zip(a,b))
            u=(1,2,3)
            rhs=tuple(sum(x*y for x,y in zip(k,u)) for k in (a,b,c))
            rhs=rhs[:2]+(rhs[2]+(i%3==1),)
        q=list(tuple(z)+(rhs[n],) for n,z in enumerate((a,b,c)))
        if i%2:q[1],q[2]=q[2],q[1]
        add("rank_deficient",8,q)
    for i in range(16):
        q=((1,0,rng.randrange(-5,6),3),(0,1,rng.randrange(-5,6),4),(0,0,1,2))
        add("matched_control",8,q)
    for _ in range(12):
        a,b=(rng.randrange(18,30) for i in range(2))
        add("unrepresentable",8,((1,-a,0,0),(0,1,0,b),(0,0,1,2)))
    for i in range(16):
        q=tuple(tuple(F(rng.randrange(-6,7),rng.randrange(1,6)) for j in range(4)) for k in range(3))
        add("rational",16,q)
    return rows


def arrs(rows,w):
    s=np.asarray([[v<0 for v in row] for row in rows],dtype=np.uint8)
    n=np.asarray([[bits(abs(v.numerator),w) for v in row] for row in rows],dtype=np.uint8)
    d=np.asarray([[bits(v.denominator,w) for v in row] for row in rows],dtype=np.uint8)
    return s,n,d


def observed(q):
    def conv(s,n,d):
        return tuple(tuple(F(-a if sign else a,b) for sign,a,b in zip(u,decode(v),decode(z))) for u,v,z in zip(s,n,d))
    return (q["status"],q["pivots"],[(c,k,r,conv(*v)) for c,k,r,v in q["records"]],q["failure"],
            conv(*q["final"]) if q["final"] is not None else None,q["witness"],q["calls"])


def score(rows,refs,b,ar,pg,sg):
    groups={};bad=[]
    for i,((g,w,x),r) in enumerate(zip(rows,refs)):
        z=observed(gauss(*arrs(x,w),b,ar,pg,sg))
        k=groups.setdefault(g,dict(n=0,exact=0,solved=0,calls=0,states={}))
        k["n"]+=1;k["exact"]+=int(z==r);k["solved"]+=int(isinstance(z[0],int));k["calls"]+=z[-1]
        state=str(z[0]);k["states"][state]=k["states"].get(state,0)+1
        if z!=r:bad.append([i,z[0],r[0],z[3],r[3],z[-1],r[-1]])
    return dict(groups=groups,errors=bad)


def train(a,rows,refs,h):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    m=GaussGates();o=torch.optim.AdamW(m.parameters(),lr=.012)
    x,s,y,z=m.inputs(a.arm)
    cfg=dict(version=1,seed=a.seed,steps=STEP,arm=a.arm,params=sum(v.numel() for v in m.parameters()),seal=h)
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";hist=[];old=0
    if a.resume:
        r=torch.load(cp,weights_only=True,map_location="cpu")
        if r["contract"]!=cfg or not 0<r["step"]<=STEP:raise ValueError("checkpoint contract")
        m.load_state_dict(r["model"]);o.load_state_dict(r["optimizer"]);old=r["step"];hist=r["history"]
    elif cp.exists():raise FileExistsError(cp)
    t=perf_counter();c=process_time()
    for j in range(old+1,STEP+1):
        loss=TF.cross_entropy(m.pivot(x),y)+TF.cross_entropy(m.status(s),z)
        o.zero_grad(set_to_none=True);loss.backward();o.step()
        if j%104==0:
            hist.append(dict(step=j,loss=float(loss.detach())))
            save(cp,dict(step=j,contract=cfg,history=hist,model=m.state_dict(),optimizer=o.state_dict()))
    pg,sg=m.eval().compiled()
    with torch.inference_mode():
        local=[torch.cat([net(v[None]).argmax(1) for v in batch]) for net,batch in ((m.pivot,x),(m.status,s))]
    _,b,ar,*_=load_stack(a.stack,a.seed)
    out=dict(config=cfg,history=hist,results=score(rows,refs,b,ar,pg,sg),
             batch_correct=[int((p.ravel()==v.numpy()).sum()) for p,v in zip((pg,sg),(y,z))],
             singleton_correct=[int(n.eq(v).sum()) for n,v in zip(local,(y,z))],
             wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:v.detach().numpy() for k,v in m.state_dict().items()})
    tmp.replace(w);out["weights_sha256"]=sha256(w.read_bytes()).hexdigest()
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(out,indent=2)+"\n");tmp.replace(a.out/"result.json")
    print(json.dumps(out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--out",type=Path)
    p.add_argument("--arm",choices=("first","unit_first"))
    p.add_argument("--seal",action="store_true");p.add_argument("--resume",action="store_true");a=p.parse_args()
    d=data();keys={arm:[key(q,w,arm) for _,w,q in d] for arm in ("first","unit_first")}
    h=dict(n=len(d),inputs=hash_doc(d),**{arm:hash_doc(k) for arm,k in keys.items()})
    if a.seal:print(json.dumps(h,indent=2))
    elif a.seed is None or a.out is None or a.arm is None:p.error("--seed, --out and --arm required")
    else:train(a,d,keys[a.arm],h)

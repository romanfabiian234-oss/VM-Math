"""Train typed term pointers and a residual-only linear equation terminal head."""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import permutations,product
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_dmath_integer_router import load_backend
from learned_arithmetic_chain import save
from linear_route_runtime import UNIQUE,NONE,ALL,finish,solve
from portable_optimizer import public_model
from train_discrete_gcd import decode
from train_four_op_register import Gate4
from train_signed_register_route import arrays

STEPS=400
TAGS=((0,0),(1,0),(1,1),(0,1))  # a,c,d,b => residual A=a-c, B=d-b, ax=b.
PERM=tuple(permutations(range(4)))
FAMILIAR=tuple(p for i,p in enumerate(PERM) if i%3!=0)
HOLD=tuple(p for i,p in enumerate(PERM) if i%3==0)
W=16


class LinearRoute(nn.Module):
    def __init__(self):
        super().__init__()
        self.loc=nn.Sequential(nn.Linear(2,20),nn.GELU(),nn.Linear(20,4))
        self.term=nn.Sequential(nn.Linear(2,16),nn.GELU(),nn.Linear(16,3))

    @torch.inference_mode()
    def compiled(self):
        x=torch.tensor(list(product(range(2),repeat=2)),dtype=torch.float32)
        return self.loc(x).numpy().reshape(2,2,4),self.term(x).argmax(1).numpy().astype(np.uint8).reshape(2,2)


def direction(a,b):
    return UNIQUE if a else NONE if b else ALL


def input_array(rows,w=W):
    tags=[];rs=[]
    for vals,p,broken in rows:
        t=[TAGS[j] for j in p]
        if broken:t[-1]=t[0]
        tags.append(t)
        rs.append(([(int(vals[j]<0),abs(vals[j].numerator),vals[j].denominator) for j in p],()))
    return (np.asarray(tags,dtype=np.uint8),*arrays(w,rs)[:3])


def oracle(rows):
    out=[]
    for vals,order,broken in rows:
        if broken:out.append((-7,None,None,None));continue
        a,c,d,b=vals
        left=a-c;right=d-b
        tag=direction(left,right)
        out.append((tag,left,right,None if tag!=UNIQUE else right/left))
    return out


def panels():
    r=Random(491031);d={}
    for name,order in (("seen_order",FAMILIAR),("hidden_order",HOLD)):
        raw=[]
        for j in range(96):
            a,b=(Fraction(r.randrange(-11,12),r.randrange(1,8)) for _ in range(2))
            delta=Fraction(r.choice((-4,-3,-2,-1,1,2,3,4)),r.randrange(1,8))
            p=r.choice(order)
            # Only one coefficient/constant changes between outcome siblings.
            raw.extend([((a,a,b,b),p,False),((a,a,b+delta,b),p,False),((a,a+delta,b,b),p,False)])
        d[name]=raw
    raw=[]
    for j in range(72):
        a,c,b,d0=(Fraction(r.randrange(-13,14),r.randrange(1,8)) for _ in range(4))
        if a==c:c+=Fraction(1,7)
        scale=Fraction(r.choice((-3,-2,2,3)),r.randrange(1,5));p=r.choice(HOLD)
        v=(a,c,d0,b)
        raw.extend([(v,p,False),((c,a,b,d0),p,False),(tuple(x*scale for x in v),p,False)])
    d["three_invariances"]=raw
    d["malformed"]=[((Fraction(1),Fraction(2),Fraction(3),Fraction(4)),p,True) for p in PERM]
    return d


def seals(rows):
    return dict(n=len(rows),input_sha256=sha256(b"".join(x.tobytes() for x in input_array(rows))).hexdigest(),
                reference_sha256=sha256(json.dumps(oracle(rows),default=str,separators=(",",":")).encode()).hexdigest())


def evaluate(backend,arith,selectors,term,rows,twins=False):
    tags,s,n,d=input_array(rows)
    ref=oracle(rows)
    status,sign,num,den,indices,res=solve(tags,s,n,d,selectors,term,backend,arith)
    ss,nn,dd=res;right=[]
    wrong_certs=0;wrong_route=0;wrong_sub=0
    for k,(case,a,b,q) in enumerate(ref):
        if case==-7:
            ok=status[k]==case and np.all(indices[k]==-1) and not num[k].any() and not den[k].any()
            right.append(bool(ok))
            continue
        role=indices[k].tolist()==[rows[k][1].index(j) for j in range(4)]
        if not role:wrong_route+=1
        x,y=decode(nn[k]),decode(dd[k])
        got=[Fraction(-m if z else m,p) if p else None for z,m,p in zip(ss[k],x,y)]
        cert=got==[a,b]
        if not cert:wrong_certs+=1
        top,bot=decode(num[k:k+1])[0],decode(den[k:k+1])[0]
        value=Fraction(-top if sign[k] else top,bot) if bot else None
        av,cv,dv,bv=rows[k][0]
        good_substitute=(case!=UNIQUE or value is not None and av*value+bv==cv*value+dv)
        if not good_substitute:wrong_sub+=1
        right.append(bool(status[k]==case and role and cert and value==q and good_substitute))
    return dict(**seals(rows),full=sum(right),wrong_certificates=wrong_certs,wrong_role_orders=wrong_route,
                wrong_substitutions=wrong_sub,status_counts={str(k):sum(int(q[0]==k) for q in ref) for k in (UNIQUE,NONE,ALL,-7)},
                strictly_all_three=sum(all(right[i:i+3]) for i in range(0,len(right),3)) if twins else None)


def causal_status(backend,arith,term):
    # Same driver, no original text/features supplied to the terminal head.
    trial=((1,0),(0,1),(0,0))
    from train_signed_register_route import bits
    n=np.asarray([[bits(a,4),bits(b,4)] for a,b in trial],dtype=np.uint8)
    d=np.asarray([[bits(1,4),bits(1,4)] for _ in trial],dtype=np.uint8)
    s=np.zeros((3,2),dtype=np.uint8)
    state,*_=finish(s,n,d,backend,arith,term)
    return state.tolist()


def train(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    m=LinearRoute();opt=torch.optim.AdamW(m.parameters(),lr=.02)
    source=a.stack/f"neural-four-op-register-v1-{a.seed}-step380.npz"
    raw,config=public_model(source)
    gate=Gate4().eval();gate.load_state_dict(raw);backend=load_backend(a.stack,a.seed)
    if config["seed"]!=a.seed or any(sha256((a.stack/p).read_bytes()).hexdigest()!=h for p,h in config["backend_weights"].items()):
        raise ValueError("wrong arithmetic lineage")
    table=gate.compiled()
    meta=dict(version=1 if a.legacy_axis else 2,seed=a.seed,steps=STEPS,params=sum(v.numel() for v in m.parameters()),
              arithmetic_sha256=sha256(source.read_bytes()).hexdigest())
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";start=0;history=[]
    if a.resume:
        x=torch.load(cp,weights_only=True,map_location="cpu")
        if x["contract"]!=meta or not 1<=x["step"]<=STEPS:raise ValueError("wrong resume")
        m.load_state_dict(x["model"]);opt.load_state_dict(x["optimizer"]);start=x["step"];history=x["history"]
    elif cp.exists():raise FileExistsError(cp)
    x=torch.tensor([[TAGS[j] for j in p] for p in FAMILIAR],dtype=torch.float32)
    y=torch.tensor([[p.index(j) for j in range(4)] for p in FAMILIAR])
    statuses=torch.tensor(list(product(range(2),repeat=2)),dtype=torch.float32)
    term=torch.tensor([direction(int(a),int(b)) for a,b in statuses.tolist()])
    wall,cpu=perf_counter(),process_time()
    for i in range(start+1,STEPS+1):
        score=m.loc(x).transpose(1,2)  # [batch, explicit role, contiguous positions]
        order_loss=(F.cross_entropy(score,y) if a.legacy_axis else
                    F.cross_entropy(score.reshape(-1,4),y.flatten()))
        loss=order_loss+F.cross_entropy(m.term(statuses),term)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if i%100==0:
            history.append(dict(step=i,loss=float(loss.detach())))
            save(cp,dict(step=i,model=m.state_dict(),optimizer=opt.state_dict(),history=history,contract=meta))
    selector,terminal=m.eval().compiled()
    result={k:evaluate(backend,table,selector,terminal,v,k!="malformed") for k,v in panels().items()}
    final=dict(config=meta,results=result,terminal_intervention=causal_status(backend,table,terminal),history=history,
               wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu)
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(meta,sort_keys=True)),
                            **{k:x.detach().numpy() for k,x in m.state_dict().items()})
    tmp.replace(w);final["weights_sha256"]=sha256(w.read_bytes()).hexdigest()
    t=a.out/"result.tmp";t.write_text(json.dumps(final,indent=2,allow_nan=False)+"\n");t.replace(a.out/"result.json")
    print(json.dumps(final,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--stack",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--resume",action="store_true");p.add_argument("--print-seals",action="store_true")
    p.add_argument("--legacy-axis",action="store_true")
    a=p.parse_args()
    if a.print_seals:print(json.dumps({k:seals(v) for k,v in panels().items()},indent=2))
    elif None in (a.seed,a.stack,a.out):p.error("seed, stack and out required")
    else:train(a)

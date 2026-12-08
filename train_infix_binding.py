"""Matched recursive-depth test of a raw-text affine role binder."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import numpy as np
import torch
from torch.nn import functional as TF

from audit_wallace_affine import input_pair
from audit_learned_rational_input import hash_doc
from audit_adaptive_rational_input import load_stack
from learned_arithmetic_chain import save
from learned_infix_binding import Binder,lex_side
from linear_route_runtime import solve
from train_affine_tree_gate import as_values
from train_signed_register_route import arrays
from train_unary_rational import oracle

N=750
BATCH=48
TRAIN=(
 ("a*x+b",(0,2)),("b+a*x",(2,0)),("x*a+b",(0,2)),("ax-b",(0,3)),
 ("-a*x+b",(1,2)),("b-a*x",(2,1)),("-b+a*x",(3,0)),("b+-a*x",(2,1)),
 ("-a*x-b",(1,3)),("x*(-a)-b",(1,3)),("(-b)-a*x",(3,1)),("(a*x)+(-b)",(0,3)),
 ("a*(-x)+b",(1,2)),("b-(x*a)",(2,1)),("-(a*x)+b",(1,2)),("-b+x*a",(3,0)),
 ("b-ax",(2,1)),("(-x)*a-b",(1,3)),("b+(-a)x",(2,1)),("b+ax",(2,0)),
 ("a*x-(-b)",(0,2)),("(-a)*(x)-b",(1,3)),("(-x*a)-b",(1,3)),("b+(a*x)",(2,0)),
)
HOLD=(
 ("-(a*x-b)",(1,2)),("-(b-x*a)",(3,0)),("-(-(a*x)+b)",(0,3)),("-(b+(-a)*x)",(3,0)),
 ("(b)-(-(a)*x)",(2,0)),("-(-b+a*x)",(2,1)),("(-(-a*x))-b",(0,3)),
 ("(-x)*(-a)+(-b)",(0,3)),("-(-x*a-b)",(0,2)),("-(b+a(-x))",(3,0)),
 ("+(-(b)+(-a)*(-x))",(3,0)),("b-(-(-a)*x)",(2,1)),
)


def rendered(t,val):
    u=str(val[0]);v=str(val[1])
    return t.translate(str.maketrans({"a":u,"b":v}))


def key(side,labels):
    _,_,vs=lex_side(side)
    tag=[];nums=[]
    for k,v in zip(labels,vs):
        tag.append(k//2)
        nums.append((k%2,v,1))
    return (tuple(tag),tuple(nums))


def side_values(src,labels):
    t,n=key(src,labels)
    x=[None,None]
    for k,(sign,v,d) in zip(t,n):x[k]=(-v if sign else v)
    return tuple(x)


def fixed():
    r=Random(14194247)
    rows=[]
    for kind in ("known_layout_large_numbers","unseen_layout","mixed_layout"):
        for i in range(96):
            num=r.sample(range(400,950),4)
            a,b=(TRAIN,TRAIN) if kind.startswith("known") else (HOLD,HOLD) if kind=="unseen_layout" else (TRAIN,HOLD)
            x,l=a[r.randrange(len(a))]
            y,m=b[r.randrange(len(b))]
            p=rendered(x,num[:2]);q=rendered(y,num[2:])
            rows.append((kind,p,q,l,m))
    return rows


def sealed(rows):
    checked=[]
    # Independent parse of actual strings; compare labels against the resulting coefficients.
    for kind,l,r,x,y in rows:
        _,pretty=input_pair(l+"="+r)
        expected,_=oracle(pretty,None)
        (a,b),(c,d)=side_values(l,x),side_values(r,y)
        res=(a-c,d-b)
        assert expected[0]=="terminal" and expected[3]==res
        checked.append(expected)
    return dict(n=len(rows),inputs=hash_doc(rows),references=hash_doc(checked)),checked


def data(seed,j):
    r=Random(10058907+seed*10**7+j*811)
    tokens=[];positions=[];labels=[]
    for _ in range(BATCH):
        text,kind=TRAIN[r.randrange(len(TRAIN))]
        p,at,_=lex_side(rendered(text,r.sample(range(1,31),2)))
        tokens.append(p);positions.append(at);labels.append(kind)
    return tuple(torch.tensor(np.asarray(t),dtype=torch.long) for t in (tokens,positions,labels))


@torch.inference_mode()
def audit(model,depth,rows,truth,params):
    x=[];p=[];labels=[];groups={}
    for g,l,r,a,b in rows:
        for t,k in ((l,a),(r,b)):
            token,i,_=lex_side(t);x.append(token);p.append(i);labels.append(k)
    guess=[]
    for i in range(0,len(x),32):
        guess.extend(model(torch.tensor(np.asarray(x[i:i+32])),torch.tensor(np.asarray(p[i:i+32])),depth).argmax(2).tolist())
    syntax,backend,ar,_,sel,z=params
    for j,((group,l,r,a,b),target) in enumerate(zip(rows,truth)):
        p,q=guess[j*2:j*2+2]
        f=groups.setdefault(group,dict(n=0,sides=0,eq_roles=0,exact=0,scope_reject=0,plain_dot=0))
        f["n"]+=1
        f["sides"]+=int(p==list(a))+int(q==list(b))
        f["eq_roles"]+=int(p==list(a) and q==list(b))
        lt,lv=key(l,p);rt,rv=key(r,q)
        tags=np.asarray([[(0,v) for v in lt]+[(1,v) for v in rt]],dtype=np.uint8)
        g,n,d,_=arrays(16,[(lv+rv,())])
        code,sign,a1,b1,idx,res=solve(tags,g,n,d,sel,z,backend,ar)
        if code[0]<0:f["scope_reject"]+=1;continue
        ab=as_values(tuple(w[0] for w in res))
        sol=as_values((sign,a1,b1)) if code[0]==0 else None
        f["exact"]+=int(int(code[0])==target[1] and ab==target[3] and sol==target[4])
        f["plain_dot"]+=int(int(code[0])==target[1] and sol==target[4])
    return groups


def run(a,rows,truth,seal):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    m=Binder();o=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.005)
    cfg=dict(version=1,steps=N,seed=a.seed,depth=a.depth,batch=BATCH,params=sum(v.numel() for v in m.parameters()),
             seal=seal,train_vocab_sha256=hash_doc(TRAIN),masked_values=True)
    a.out.mkdir(parents=True,exist_ok=True)
    cp=a.out/"resume.pt";hist=[];start=0
    if a.resume:
        d=torch.load(cp,weights_only=True,map_location="cpu")
        if d["contract"]!=cfg or not 0<d["step"]<=N:raise ValueError("wrong checkpoint")
        m.load_state_dict(d["model"]);o.load_state_dict(d["optimizer"]);hist=d["history"];start=d["step"]
    elif cp.exists():raise FileExistsError(cp)
    t=perf_counter();c=process_time();m.train()
    for j in range(start+1,N+1):
        q,ix,y=data(a.seed,j)
        pred=m(q,ix,a.depth)
        loss=TF.cross_entropy(pred.flatten(0,1),y.flatten())
        o.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
        if j%150==0:
            hist.append(dict(step=j,loss=float(loss.detach()),in_batch=float(pred.argmax(2).eq(y).float().mean())))
            save(cp,dict(step=j,contract=cfg,history=hist,model=m.state_dict(),optimizer=o.state_dict()))
            print(json.dumps(hist[-1]),flush=True)
    fit=perf_counter()-t
    trial=audit(m.eval(),a.depth,rows,truth,load_stack(a.stack,a.seed))
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:v.detach().numpy() for k,v in m.state_dict().items()})
    tmp.replace(w)
    out=dict(config=cfg,history=hist,results=trial,fit_seconds=fit,wall_seconds=perf_counter()-t,
             cpu_seconds=process_time()-c,weights_sha256=sha256(w.read_bytes()).hexdigest())
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(out,indent=2)+"\n");tmp.replace(a.out/"result.json")
    print(json.dumps(out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--depth",type=int,choices=(1,4))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path);p.add_argument("--seal",action="store_true");p.add_argument("--resume",action="store_true")
    a=p.parse_args();rows=fixed();s,k=sealed(rows)
    if a.seal:
        for t,l in TRAIN+HOLD:
            p=rendered(t,(36,23))
            got=oracle(input_pair(p+"=1")[1],None)[0][3]
            aa,bb=side_values(p,l);assert got==(aa,1-bb),(p,got,l)
        print(json.dumps(s,indent=2))
    elif any(v is None for v in (a.seed,a.depth,a.out)):p.error("--depth, --seed, --out are required")
    else:run(a,rows,k,s)

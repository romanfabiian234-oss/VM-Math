"""Matched spelling/local-subword trial with sealed relation and refusal controls."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import numpy as np
import torch
from torch.nn import functional as F

from audit_adaptive_system_width import packed,stack
from audit_learned_rational_input import hash_doc
from discrete_linear_system import jvp
from learned_arithmetic_chain import save
from learned_statement_bind import SUM,XY,YX,WEIGHT,REFUSAL,MAX,TOKEN,emit
from statement_subword import LexicalBinder,encoding
from train_discrete_linear_system import normalized,source
from train_statement_bind import ENTITIES,HIDDEN

STEPS=1050
B=48
# Notice headings: sum, ordered first-minus-second, price, and non-constraint label.
FAMILIES={
 "sum":(("aggregate","aggregates","aggregation"),("sum","sums","summation"),("total","totals","totaling"),
        ("combination","combinations","combining"),("tally","tallies","tallying")),
 "diff":(("difference","differences","differential"),("excess","excesses","exceedance"),
         ("surplus","surpluses","surplusage"),("deviation","deviations","deviating"),("gap","gaps","gapping")),
 "weight":(("price","prices","pricing"),("charge","charges","charging"),("billing","billed","bills"),
           ("cost","costs","costing"),("tariff","tariffs","tariffing")),
 "refuse":(("catalog","catalogs","cataloging"),("label","labels","labeling"),("register","registers","registering"),
           ("index","indices","indexing"),("poster","posters","posting")),
}
AUX=("filed under this sheet","written on the bottom","the notice is placed inside the binder")
DISTRACT=tuple(x[4][2] for x in FAMILIES.values())


def notice(mode,names,flip,nums,w,r,distract=False):
    a,b=names[::-1] if flip else names
    x,y,n=nums
    if mode=="weight":
        chunks=((f"{w} for each {a} {x}",0),(f"{w} for each {b} {y}",1),(f"combined {w} {n}",2))
        chunks=list(chunks);r.shuffle(chunks)
        raw=" ; ".join(c[0] for c in chunks)
        return raw+".",WEIGHT,tuple(1-k if flip and k<2 else k for _,k in chunks),((y,x) if flip else (x,y))+(n,)
    shapes=(
        f"{a} and {b} ; {w} {n}",
        f"{w} {n} ; {a} and {b}",
        f"for {a} and {b} the notice shows {w} {n}",
        f"{a} and {b} on the sheet ; recorded {w} {n}",
    )
    raw=shapes[r.randrange(len(shapes))]
    if distract:
        raw+=f" ; {r.choice(AUX)} {r.choice(DISTRACT)}"
    if mode=="sum":k=SUM;q=(1,1,n)
    elif mode=="diff":k=YX if flip else XY;q=((-1,1) if flip else (1,-1))+(n,)
    else:k=REFUSAL;q=None
    return raw+".",k,(),q


def vocabulary():
    tokens=set()
    for g,rows in FAMILIES.items():
        for group in rows[:-1]:
            for w in group[:2]:
                for s in range(16):
                    q=notice(g,("xmark","ymark"),False,(3,2,5),w,Random(s))[0]
                    tokens.update(z.lower() for z in TOKEN.findall(q) if z.strip() and not z.isdigit() and z not in ("xmark","ymark"))
    vv=("<pad>","<unk>","<x>","<y>","<n>")+tuple(sorted(tokens))
    return {x:i for i,x in enumerate(vv)}


def batch(s,j,mode,voc):
    r=Random(19209591+s*10**7+j*1913);arrays=([],[],[],[])
    for k in range(B):
        g=("sum","diff","weight","refuse")[(k+j)%4]
        n=tuple(r.sample(ENTITIES,2));flip=bool(r.randrange(2));nums=(r.randrange(2,15),r.randrange(3,17),r.randrange(1,100))
        w=FAMILIES[g][r.randrange(4)][r.randrange(2)]
        q,cls,rs,_=notice(g,n,flip,nums,w,r)
        state=Random(r.randrange(2**31));x,c,_,pos=encoding(q,n,voc,mode,drop=state)
        yy=np.full(MAX,-100,dtype=np.int64)
        for p,t in zip(pos,rs):yy[p]=t
        for a,z in zip(arrays,(x,c,cls,yy)):a.append(z)
    return tuple(torch.tensor(np.asarray(v)) for v in arrays)


def held():
    rr=[]
    for kind in ("familiar","held_form","held_stem","distractor"):
        r=Random(7399416)
        for i in range(64):
            names=tuple(r.sample(HIDDEN,2));u,v=r.sample(range(5,17),2);a,b=r.sample(range(3,17),2)
            rank=(r.randrange(4),r.randrange(4));forms=(r.randrange(2),r.randrange(2))
            f=lambda g,j:(FAMILIES[g][-1][2] if kind=="held_stem" else
                          FAMILIES[g][rank[j]][2 if kind=="held_form" else forms[j]])
            a0=("weight",(a,b,a*u+b*v)) if i%2 else ("sum",(0,0,u+v))
            b0=("refuse",(0,0,18)) if i%8==0 else ("diff",(0,0,abs(u-v)))
            A=notice(a0[0],names,False,a0[1],f(a0[0],0),Random(i*61+1122),kind=="distractor")
            C=notice(b0[0],names,u<v,b0[1],f(b0[0],1),Random(i*67+5142),kind=="distractor")
            gold=source(tuple(Fraction(v) for v in A[-1]+C[-1])) if C[-1] is not None else None
            rr.append((kind,names,A,C,gold))
    return rr


@torch.inference_mode()
def audit(m,mode,rows,ctx,voc):
    s={};tt=[];cc=[];meta=[]
    for _g,n,a,b,_ in rows:
        for z in (a,b):
            q,x,v,p=encoding(z[0],n,voc,mode);tt.append(q);cc.append(x);meta.append((v,p))
    rs=[]
    for i in range(0,len(tt),32):
        p,q=m(torch.tensor(np.asarray(tt[i:i+32])),torch.tensor(np.asarray(cc[i:i+32])))
        rs.extend(zip(p.argmax(1).tolist(),q.argmax(2).tolist()))
    for i,(g,n,a,b,k) in enumerate(rows):
        z=s.setdefault(g,Counter(n=0,exact=0,answer=0,statement_exact=0,false_accept=0))
        z["n"]+=1;ex=[]
        for j,ref in enumerate((a,b)):
            ix=i*2+j;m0,roles=rs[ix];v,ps=meta[ix]
            h=emit(m0,roles,ps,v);z["statement_exact"]+=int(h==ref[-1]);ex.append(h)
        if all(u is not None for u in ex):
            f=normalized(jvp(*packed(tuple(Fraction(y) for row in ex for y in row)),*ctx))
            if k is not None:
                z["answer"]+=int(f[1]==k[1] and f[5]==k[5])
                z["exact"]+=int(f==k and ex==[a[-1],b[-1]])
            else:z["false_accept"]+=1
        elif k is None:
            z["answer"]+=1;z["exact"]+=int(ex==[a[-1],b[-1]])
    return s


def train(a,rows,seal):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    v=vocabulary();m=LexicalBinder(len(v));o=torch.optim.AdamW(m.parameters(),lr=.0016)
    cfg=dict(version=1,seed=a.seed,mode=a.mode,steps=STEPS,params=sum(p.numel() for p in m.parameters()),
             vocab=v,training=hash_doc(FAMILIES),held=seal)
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";old=0;history=[]
    if a.resume:
        state=torch.load(cp,weights_only=True,map_location="cpu")
        if state["contract"]!=cfg or not 0<state["step"]<=STEPS:raise ValueError("checkpoint mismatch")
        m.load_state_dict(state["model"]);o.load_state_dict(state["optimizer"]);old=state["step"];history=state["history"]
    elif cp.exists():raise FileExistsError(cp)
    t=perf_counter();c=process_time()
    for j in range(old+1,STEPS+1):
        x,m0,y,z=batch(a.seed,j,a.mode,v)
        p,q=m(x,m0);loss=F.cross_entropy(p,y)+F.cross_entropy(q.flatten(0,1),z.flatten())
        o.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
        if j%210==0:
            history.append(dict(step=j,loss=float(loss.detach())))
            save(cp,dict(step=j,history=history,contract=cfg,optimizer=o.state_dict(),model=m.state_dict()))
    r=dict(config=cfg,history=history,resumed_from_step=old,results=audit(m.eval(),a.mode,rows,stack(a.seed,a.stack),v),
           wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:n.detach().numpy() for k,n in m.state_dict().items()})
    tmp.replace(w);r["weights_sha256"]=sha256(w.read_bytes()).hexdigest()
    tmp=a.out/"result.tmp";tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(a.out/"result.json")
    print(json.dumps(r))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--mode",choices=("subword","opaque"));p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--out",type=Path);p.add_argument("--resume",action="store_true");p.add_argument("--seal",action="store_true");a=p.parse_args()
    rows=held()
    voc=vocabulary()
    assert all(group[2] not in voc for cls in FAMILIES.values() for group in cls)
    h=dict(n=len(rows),inputs=hash_doc(rows),vocab=hash_doc(voc))
    if a.seal:print(json.dumps(h,indent=2))
    elif any(z is None for z in (a.seed,a.mode,a.out)):p.error("--seed, --mode and --out required")
    else:train(a,rows,h)

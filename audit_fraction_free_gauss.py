"""Matched exact-certified audit of learned fraction-free 3×3 updates."""
import argparse
from collections import Counter
from fractions import Fraction as F
import json
from math import gcd
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import fits,load_stack
from audit_learned_rational_input import hash_doc
from fraction_free_gauss import fraction_free
from learned_gauss_three import UNIQUE,NONE,RANK_ONE,RANK_TWO,PLANE,gauss
from portable_optimizer import public_model
from train_discrete_gcd import decode
from train_gauss_three import GaussGates,arrs,key,matrix_rank,observed,determinant


def data():
    r=Random(3011667);rows=[]
    def add(g,w,m):
        q=tuple(tuple(map(F,z)) for z in m)
        if not all(fits(z,w) for a in q for z in a):raise ValueError("literal contract")
        rows.append((g,w,q))
    for i in range(60):
        while True:
            a,b,c=[tuple(r.randint(-14,14) for j in range(3)) for k in range(3)]
            if determinant((a,b,c)):break
        x,y,z=[r.randint(-3,3) for j in range(3)]
        q=[a+(a[0]*x+a[1]*y+a[2]*z,),b+(b[0]*x+b[1]*y+b[2]*z,),c+(c[0]*x+c[1]*y+c[2]*z,)]
        if i%2:q=q[1:]+q[:1]
        if i%3==0:q=[(m[1],m[0],m[2],m[3]) for m in q]
        add("integer_new_full_rank",8,q)
    for i in range(24):
        a=tuple(r.randint(-9,9) for _ in range(3));b=tuple(r.randint(-9,9) for _ in range(3))
        k=r.choice((-2,-1,1,2));c=tuple(x+k*y for x,y in zip(a,b))
        z=lambda u:sum((i+1)*a for i,a in enumerate(u))
        q=(a+(z(a),),b+(z(b),),c+(z(c)+i%2,))
        add("dependent_shifted_rhs",8,q if i%3 else q[1:]+q[:1])
    for i in range(12):
        a,b=(r.randrange(20,40) for j in range(2))
        add("true_overflow",8,((1,-a,0,0),(0,1,0,b),(0,0,1,i-6)))
    for i in range(12):
        z=tuple(tuple(F(r.randrange(-8,9),r.randrange(1,6)) for j in range(4)) for k in range(3))
        add("fractional_control",16,z)
    for i in range(12):
        q=((1,0,i%3,2),(0,1,0,3),(0,0,i%2,i%3 if i%2 else 0))
        add("little_control",8,q)
    return rows


def exact_against(t,w,primitive):
    if any(x.denominator!=1 for row in t for x in row):
        return ("fractional",key(t,w,"unit_first"))
    a=[list(x) for x in t];tr=[];receipts=[];pb=[];pivs=[]
    def freeze():return tuple(tuple(r) for r in a)
    def out(status,error=None,final=None,w=None):
        return "cross",(status,pivs,tr,error,final,w,receipts)
    for col in range(3):
        rank=len(pb)
        rows=[j for j in range(rank,3) if a[j][col]]
        p=next((i for i in rows if abs(a[i][col])==1),rows[0] if rows else 3)
        pivs.append((col,p))
        if p==3:continue
        if p!=rank:a[rank],a[p]=a[p],a[rank];tr.append((col,"swap",p,freeze()))
        for k in range(3):
            if k==rank or not a[k][col]:continue
            wide=tuple(a[rank][col]*x-a[k][col]*y for x,y in zip(a[k],a[rank]))
            factor=(gcd(*(abs(x.numerator) for x in wide)) or 1) if primitive else 1
            v=[n/factor for n in wide]
            receipts.append((col,k,wide,factor))
            bad=next((j for j,q in enumerate(v) if not fits(q,w)),None)
            if bad is not None:return out("overflow",(col,"cross",k,bad))
            a[k]=v;tr.append((col,"cross",k,freeze()))
        pb.append(col)
    for k,col in enumerate(pb):
        p=a[k][col]
        if p==1:continue
        z=[v/p for v in a[k]]
        bad=next((i for i,v in enumerate(z) if not fits(v,w)),None)
        if bad is not None:return out("overflow",(col,"normalize",k,bad,0))
        a[k]=z;tr.append((col,"normalize",k,freeze()))
    witness=next((i for i,q in enumerate(a) if not any(q[:3]) and q[3]),None)
    rank=matrix_rank(t,3);assert rank==len(pb) and (matrix_rank(t,4)!=rank)==(witness is not None)
    if witness is None:
        z=[F(0)]*3
        for i,j in enumerate(pb):z[j]=a[i][3]
        assert all(sum(x*y for x,y in zip(row,z))==row[3] for row in t)
        for i in set(range(3))-set(pb):
            v=[F(0)]*3;v[i]=F(1)
            for k,j in enumerate(pb):v[j]=-a[k][i]
            assert all(not sum(x*y for x,y in zip(row,v)) for row in t)
    return out(NONE if witness is not None else (PLANE,RANK_ONE,RANK_TWO,UNIQUE)[rank],final=freeze(),w=witness)


def actual(z):
    x=z["trace"]
    base=observed(x)
    if z["branch"]=="fractional":return ("fractional",base)
    r=[(c,j,tuple(F(-n if s else n) for s,n in zip(v["wide_sign"],decode(v["wide"]))),decode(v["factor"][None])[0])
       for c,j,v in x["receipts"]]
    return "cross",(*base[:-1],r)


def trial(rows,keys,param):
    calls={};groups={};elapsed=Counter();errors=[]
    modes=("old","cross_no_gcd","cross_primitive")
    for i,((g,w,q),(ko,ks,kp)) in enumerate(zip(rows,keys)):
        context=(*arrs(q,w),*param)
        for mode in modes[i%3:]+modes[:i%3]:
            t=perf_counter()
            if mode=="old":
                z=observed(gauss(*context));ref=ko;count=Counter(learned_cell_ops=z[-1]);state=z[0]
            else:
                r=fraction_free(*context,primitive=mode=="cross_primitive");z=actual(r);ref=kp if mode=="cross_primitive" else ks
                q=r["trace"];state=q["status"];count=Counter(call_proxy=q["calls"])
                for _,_,v in q.get("receipts",[]):
                    count.update({a:v[a] for a in ("gcds","divisions","product_passes")})
            elapsed[mode]+=perf_counter()-t
            calls.setdefault(mode,Counter()).update(count)
            x=groups.setdefault(g,{}).setdefault(mode,Counter());x["n"]+=1;x["exact"]+=int(z==ref);x["bounded"]+=int(isinstance(state,int))
            if z!=ref:errors.append([i,mode,state,ref[0] if mode=="old" else ref[1][0]])
    return dict(groups=groups,elapsed=elapsed,work=calls,errors=errors)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--weights",type=Path);p.add_argument("--seal",action="store_true");p.add_argument("--out",type=Path);a=p.parse_args()
    d=data();k=[(key(q,w,"unit_first"),exact_against(q,w,False),exact_against(q,w,True)) for _,w,q in d]
    h=dict(n=len(d),input_sha256=hash_doc(d),ref_sha256=hash_doc(k))
    if a.seal:print(json.dumps(h,indent=2))
    else:
        if a.seed is None or a.out is None or a.weights is None:p.error("--seed, --weights and --out required")
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);c=process_time()
        m=GaussGates().eval();v,cfg=public_model(a.weights)
        if cfg["seed"]!=a.seed or cfg["arm"]!="unit_first":raise ValueError("pivots")
        m.load_state_dict(v);_,b,ar,*_=load_stack(a.stack,a.seed)
        r=dict(seed=a.seed,seal=h,**trial(d,k,(b,ar,*m.compiled())),cpu_seconds=process_time()-c)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(r))

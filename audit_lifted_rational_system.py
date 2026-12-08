"""Separate exact-reference test of rational-to-integer learned lifting."""
import argparse
from collections import Counter
from fractions import Fraction as F
import json
from math import gcd,lcm
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import torch

from audit_adaptive_system_width import packed,stack
from audit_learned_rational_input import hash_doc
from lifted_rational_system import solve_lifted
from train_discrete_gcd import decode
from train_discrete_linear_system import normalized,source


def data():
    r=Random(6702217);out=[]
    for i in range(28):
        a,b=r.sample([79,83,89,97,101,103,107,109],2)
        while True:
            k=r.randint(36000,61000)
            if gcd(k*(k-1)*(k-2),a*b)==1:break
        x=r.choice((-8,-7,-4,-2,2,3,4,8));y=-x
        z=(F(k,a),F(k-1,a),F(x,a),F(k-1,b),F(k-2,b),F(x,b))
        if i%2:z=z[3:]+z[:3]
        if i%3==0:z=(z[1],z[0],z[2],z[4],z[3],z[5])
        out.append(("rational_cancellation",z))
    for i in range(18):
        q=tuple(F(r.randrange(-11,12),r.randrange(2,20)) for j in range(6))
        out.append(("ordinary_fractional",q))
    for i in range(14):
        a,b,c=r.sample([601,607,613,617,619,631,641,643],3)
        q=(F(1,a),F(2,b),F(-4,c),F(1,2),F(3,4),F(7,5))
        out.append(("lcm_beyond",q))
    for i in range(14):
        a,b=r.randrange(8501,11500),r.randrange(8501,11500)
        while a%3==0:a+=1
        while b%3==0:b+=1
        q=(F(1),F(-a),F(0),F(0),F(1),F(b,3))
        out.append(("true_overflow",q))
    for i in range(10):
        a,b=r.sample([601,607,613,617,619,631,641,643],2)
        q=(F(r.randrange(100,300),a),F(r.randrange(100,300),b),F(1,a),
           F(r.randrange(100,300),a),F(r.randrange(100,300),b),F(1,b))
        if expect(q)[1]!="lift_overflow_original":continue
        out.append(("safe_fallback",q))
    if sum(g=="safe_fallback" for g,_ in out)<8:raise ValueError("fallback panel lacks coverage")
    for i in range(12):
        q=tuple(F(r.randrange(-9,10),1) for j in range(6))
        out.append(("integer_control",q))
    return out


def expect(q):
    if all(w.denominator==1 for w in q):
        r=source(q,24,fused=True)
        return r,"integer",r,"integer",None
    fac=tuple(lcm(*(w.denominator for w in q[i:i+3])) for i in (0,3))
    old=source(q,24)
    v=tuple(q[i]*fac[i//3] for i in range(6))
    if max(vv.bit_length() for vv in fac)>24 or max(abs(w.numerator).bit_length() for w in v)>24:
        return old,"lift_unavailable",old,"lift_unavailable",None
    assert all(w.denominator==1 for w in v)
    alt=source(v,24,fused=True)
    check=(fac,v)
    if alt[1]=="overflow":return old,"lift_overflow_original",old,"shadow",check
    if isinstance(old[1],int):assert old[1]==alt[1] and old[5]==alt[5]
    return alt,"lifted",old,"shadow",check


def score(data,keys,ctx):
    err=[];summary={};t=Counter();work={}
    for i,((g,q),k) in enumerate(zip(data,keys)):
        for name,shadow in (("apply",False),("shadow",True))[::1 if i%2==0 else -1]:
            st=perf_counter();r=solve_lifted(*packed(q),*ctx,shadow=shadow)
            t[name]+=perf_counter()-st
            m,branch=(k[2],k[3]) if shadow else (k[0],k[1])
            z=normalized(r["result"])
            p=r["lift"];cert=None
            if r["roots"] is not None:
                cert=(tuple(decode(p["lcms"])),tuple(F(-v if q[j]<0 else v) for j,v in enumerate(decode(r["roots"]))))
            ok=z==m and r["branch"]==branch and cert==k[4]
            sh=summary.setdefault(g,{}).setdefault(name,Counter())
            sh["n"]+=1;sh["exact"]+=int(ok);sh[str(z[1])]+=1;sh["branch."+r["branch"]]+=1
            work.setdefault(name,Counter()).update(r["lift"]["work"])
            if not ok:err.append([i,g,name,z[:2],m[:2],r["branch"],branch])
    return dict(groups=summary,errors=err,wall_seconds=t,arithmetic_work=work)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--out",type=Path);p.add_argument("--seal",action="store_true");a=p.parse_args()
    d=data();keys=[expect(r) for _,r in d]
    s=dict(n=len(d),input_sha256=hash_doc(d),ref_sha256=hash_doc(keys))
    if a.seal:print(json.dumps(s,indent=2))
    else:
        if a.seed is None or a.out is None:p.error("--seed and --out required")
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);c=process_time()
        out=dict(seed=a.seed,seal=s,**score(d,keys,stack(a.seed,a.stack)),cpu_seconds=process_time()-c)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(out,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(out))

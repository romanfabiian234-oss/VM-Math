"""Matched learned integer normalization versus normalization-withheld shadow."""
import argparse
from collections import Counter
from fractions import Fraction as F
import json
from math import gcd
from pathlib import Path
from random import Random
from time import perf_counter,process_time

import torch

from audit_adaptive_system_width import packed,stack
from audit_learned_rational_input import hash_doc
from normalized_learned_system import solve_normalized
from train_discrete_gcd import decode
from train_discrete_linear_system import normalized,source,UNIQUE


def cases():
    r=Random(54119918);out=[]
    for i in range(24):
        a,b,d,e=(r.choice((-3,-2,-1,1,2,3)) for j in range(4))
        if a*e==b*d:e+=1
        if a*e==b*d:d+=1
        if a*e==b*d:raise ValueError("bad generator")
        x,y=(r.randrange(-3,4) for j in range(2))
        q=(a,b,a*x+b*y,d,e,d*x+e*y)
        k,l=(r.randrange(275,446) for j in range(2))
        scale=tuple(u*v for u,v in zip(q,(k,k,k,l,l,l)))
        if i%2:scale=scale[3:]+scale[:3];q=q[3:]+q[:3]
        if i%3==0:scale=tuple(-v for v in scale[:3])+scale[3:]
        out.append(("scaled",tuple(map(F,scale))))
        out.append(("parent",tuple(map(F,q))))
        if i<12:
            z=list(scale);z[2]+=1;z[5]-=1
            out.append(("corrupted_rhs",tuple(map(F,z))))
    for i in range(12):
        a,b=(r.randrange(4800,6000) for j in range(2))
        z=(1,-a,0,0,1,b)
        out.append(("true_overflow",tuple(map(F,z))))
    for i in range(8):
        a=r.randrange(55000,60000);z=(a,a-1,-1,a-1,a-2,-1)
        out.append(("coprime_oversized",tuple(map(F,z))))
    for i in range(8):
        a,b=(r.randrange(190,375) for j in range(2))
        z=(a,2*a,a,b,2*b,b+i%2)
        out.append(("rank_one_or_inconsistent",tuple(map(F,z))))
    for i in range(8):
        k,l=(r.randrange(2,9) for j in range(2))
        z=(F(1,k),F(3,l),F(7,5),F(-2,l),F(1,k),F(-1,3))
        out.append(("nonintegral",z))
    for i in range(4):
        z=(0,0,0,0,0,8*i)
        out.append(("constant_only",tuple(map(F,z))))
    return out


def reference(q):
    out=[];mono=[]
    for i in (0,3):
        row=q[i:i+3]
        if any(v.denominator!=1 for v in row):
            a='nonintegral';g=None;roots=row
        elif not any(row):
            a='all_zero';g=None;roots=row
        else:
            g=gcd(*(abs(v.numerator) for v in row))
            a='primitive' if g==1 else 'divided';roots=tuple(v/g for v in row)
            assert tuple(v*g for v in roots)==row and g>0
        mono.extend(roots);out.append((a,g))
    mode=lambda x: (source(x,16),source(x,24))
    return tuple(out),tuple(mono),mode(q),mode(mono)


def summary(mat,keys,params):
    counts={};work={};dur=Counter();bad=[];rescue=Counter()
    def test_real(z):
        return [(r['state'],decode(r['gcd'][None])[0] if r['gcd'] is not None else None) for r in z["normalization"]]
    for i,((panel,q),(policy,roots,orig,normal)) in enumerate(zip(mat,keys)):
        pair={}
        for name in (("shadow","divide") if i%2==0 else ("divide","shadow")):
            t=perf_counter();s,n,d=packed(q)
            z=solve_normalized(s,n,d,*params,shadow=name=="shadow",reuse=False)
            dur[name]+=perf_counter()-t
            width=orig if name=="shadow" else normal
            retry=width[0][1]=="overflow"
            wanted=width[int(retry)]
            real=normalized(z["result"]);pair[name]=real
            w=work.setdefault(name,Counter())
            w.update(z["normalization_work"]);w["minor_calls"]+=z["minor_calls"];w["retries"]+=len(z["attempts"])-1
            k=counts.setdefault(panel,{}).setdefault(name,[0,0]);k[0]+=int(real==wanted);k[1]+=1
            pred=tuple(F(-v if q[j]<0 else v,q[j].denominator) for j,v in enumerate(decode(z["roots"])))
            if real!=wanted or tuple(test_real(z))!=policy or pred!=roots or (len(z["attempts"])==2)!=retry:
                bad.append([i,name,real[:2],wanted[:2]])
            if panel=="scaled" and name=="divide" and orig[0][1]=="overflow" and real[1]==UNIQUE and len(z["attempts"])==1:
                rescue["scaled16"]+=1
            if panel=="true_overflow" and isinstance(real[1],int):rescue["unrepresentable_false_success"]+=1
        if all(v[1]==UNIQUE for v in pair.values()) and pair["shadow"][5]!=pair["divide"][5]:
            bad.append([i,"unique_solution_changed"])
    return dict(groups=counts,work=work,seconds=dur,errors=bad,rescues=rescue)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--out",type=Path);p.add_argument("--seal",action="store_true");a=p.parse_args()
    data=cases();keys=[reference(q) for _,q in data]
    s=dict(n=len(data),input_sha256=hash_doc(data),reference_sha256=hash_doc(keys))
    if a.seal:print(json.dumps(s,indent=2))
    else:
        if a.seed is None or a.out is None:p.error("--seed and --out required")
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);c=process_time()
        out=dict(seal=s,seed=a.seed,**summary(data,keys,stack(a.seed,a.stack)),cpu_seconds=process_time()-c)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(out,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(out))

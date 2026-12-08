"""Execute frozen selected plans with learned rational arithmetic, without oracle fallback."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from audit_dmath_integer_router import load_backend
from discrete_rational_runtime import rational
from portable_optimizer import public_model
from train_fraction_candidate_ranker import PROGRAMS,NO,Rank,batch,hold,output,seal


def bits_v(v,w):
    return np.asarray([[int(b) for b in f"{x:0{w}b}"] for x in v],dtype=np.uint8)


@torch.inference_mode()
def check(net,backend,d):
    x,p,n,y=batch(d);pred=net(x,p,n).argmax(1).tolist()
    target=y.tolist()
    ok_plan=[a==b for a,b in zip(pred,target)]
    combined=np.ones(len(d),dtype=bool)
    totals={}
    for k,lits in enumerate(((6,21,57),(8,22,58))):
        frac=tuple(Fraction(x,(3,3,3)[j] if k==0 else (5,5,5)[j]) for j,x in enumerate(lits))
        gold=[output(t,frac) for t in target]
        observed=[None]*len(d)
        active=[i for i,j in enumerate(pred) if j!=NO]
        invalid=set()
        if active:
            selected=[PROGRAMS[pred[i]] for i in active]
            columns=zip(*[(frac[a].numerator,frac[a].denominator,frac[b].numerator,frac[b].denominator) for _,a,b in selected])
            width=max(max(v.numerator.bit_length(),v.denominator.bit_length()) for v in frac)
            args=[bits_v(xs,width) for xs in columns]
            flag=np.asarray([z=="SUB" for z,*_ in selected],dtype=np.uint8)
            sign,num,den,status,_=rational(*args,flag,*backend)
            for j,i in enumerate(active):
                if status[j]!=1:invalid.add(i);continue
                z,u=(int("".join(map(str,v[j])),2) for v in (num,den))
                observed[i]=Fraction((-1 if sign[j] else 1)*z,u)
        equal=np.asarray([i not in invalid and a==b for i,(a,b) in enumerate(zip(gold,observed))])
        combined&=equal
        totals[str(k)]=dict(exact=int(equal.sum()),internal_errors=len(invalid),
                           coincidental=int((equal&~np.asarray(ok_plan)).sum()),
                           errors_with_correct_plan=int((~equal&np.asarray(ok_plan)).sum()))
    return dict(source=seal(d),exact_plan=sum(ok_plan),exact_under_both=int(combined.sum()),probes=totals)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("routers",nargs="+",type=Path)
    c=p.parse_args(); torch.set_num_threads(1)
    out={};tests=hold()
    for w in c.routers:
        s,m=public_model(w);model=Rank().eval();model.load_state_dict(s)
        b=load_backend(c.base,m["seed"])
        out[f'{m["seed"]}-{m["arm"]}']=dict(router_sha256=sha256(w.read_bytes()).hexdigest(),
                    results={k:check(model,b,d) for k,d in tests.items()})
    print(json.dumps(out,indent=2,allow_nan=False))

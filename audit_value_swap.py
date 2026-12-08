"""Frozen end-to-end value-word probe with entity-order consistency and count domain checks."""
import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import torch

from audit_adaptive_system_width import stack
from audit_learned_rational_input import hash_doc
from portable_optimizer import public_model
from train_discrete_linear_system import source
from train_value_word_binder import numeric,predict_one
from value_word_binder import ValueBinder


def prepare(raw):
    d=json.loads(raw)
    if [q["id"] for q in d]!=[f"P{i:02}" for i in range(1,9)]+[f"N{i:02}" for i in range(1,5)]:
        raise ValueError("fixture IDs")
    for v in d:
        q=v["values"];exp=v["answer"]
        if q is None:
            if exp is not None:raise ValueError("inconsistent missing information")
            continue
        c,p,s,t=q
        k=source(tuple(map(F,(1,1,c,p,s,t))),24,fused=True)
        if k[1]!=0:raise ValueError("expected a defined rational system")
        x,y=k[5]
        if exp is not None:
            if (x,y)!=tuple(exp):raise ValueError("answer mismatch")
        elif x>=0 and y>=0 and x.denominator==1 and y.denominator==1:
            raise ValueError("unexpected valid count")
    return d,dict(n=len(d),input_sha256=sha256(raw).hexdigest(),key_seal=hash_doc([q["answer"] for q in d]))


def accepted(row,p):
    z=numeric(row,*p)
    if z[1]!=0:return None,"linear_status:"+str(z[1])
    x,y=z[5]
    if any(r.denominator!=1 or r<0 for r in (x,y)):return None,"not_nonnegative_integer_counts"
    return [int(x),int(y)],"unique"


def measure(data,m,v,mode,p):
    c={};notes=[]
    for q in data:
        text,names=q["text"],tuple(q["entities"])
        try:A=predict_one(m,text,names,v,mode)
        except ValueError as e:A=None;issue=str(e)
        else:issue=None
        try:B=predict_one(m,text,names[::-1],v,mode)
        except ValueError:B=None
        pair=None
        if A is not None and B is not None:
            # Compare source addresses, not only a possible equal numeric value.
            sb=B[1]
            if A[1]==(sb[0],sb[2],sb[1],sb[3]):pair=A
        for track,z in (("single",A),("entity_swap_verified",pair)):
            row=None if z is None else z[0]
            sol,reason=accepted(row,p) if row is not None else (None,issue or "binding_declined")
            a=c.setdefault(track,Counter(n=0,eligible=0,row_exact=0,exact_positive=0,positive=0,refused_positive=0,
                                          wrong_positive=0,negative=0,correct_negative=0,false_positive=0))
            a["n"]+=1;a["eligible"]+=int(issue is None)
            if q["values"] is not None:a["row_exact"]+=int(row==tuple(q["values"]))
            if q["answer"] is not None:
                a["positive"]+=1;a["exact_positive"]+=int(sol==q["answer"])
                a["refused_positive"]+=int(sol is None);a["wrong_positive"]+=int(sol is not None and sol!=q["answer"])
            else:
                a["negative"]+=1;a["correct_negative"]+=int(sol is None);a["false_positive"]+=int(sol is not None)
            notes.append(dict(id=q["id"],mode=track,accepted=sol is not None,reason=reason,
                              row_exact=(row==tuple(q["values"])) if q["values"] is not None else None))
    return dict(counts=c,notes=notes)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--tag",type=Path);p.add_argument("--pointer",type=Path)
    p.add_argument("--out",type=Path);p.add_argument("--seal",action="store_true");a=p.parse_args()
    rows,h=prepare(a.inputs.read_bytes())
    if a.seal:print(json.dumps(h,indent=2))
    else:
        if any(k is None for k in (a.seed,a.out,a.tag,a.pointer)):p.error("--seed, both weights, and --out required")
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
        c=process_time();p0=stack(a.seed,a.stack);book={}
        for name,ck in (("tag",a.tag),("pointer",a.pointer)):
            v,g=public_model(ck)
            if g["seed"]!=a.seed or g["mode"]!=name:raise ValueError("mismatched checkpoint")
            m=ValueBinder(len(g["vocab"])).eval();m.load_state_dict(v)
            book[name]=measure(rows,m,g["vocab"],name,p0)
        d=dict(seed=a.seed,seal=h,results=book,cpu_seconds=process_time()-c)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp");tmp.write_text(json.dumps(d,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(d))

"""Evaluation-only audit for a presealed, author-origin classroom formula set.

The fixture is a separate JSON list with id, raw ASCII transcription and the
independent printed key. None of those labels goes into VM-Math inference.
"""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter,process_time

import numpy as np
import torch

from audit_adaptive_rational_input import actual,load_stack
from audit_learned_rational_input import hash_doc
from expression_eval import Unsupported
from learned_unary_rational import solve_signed
from portable_optimizer import public_model
from train_unary_rational import SignRole,oracle

PRINTED=re.compile(r"[0-9]+|[A-Za-z]|[()+*/= -]+",re.ASCII)
NORM=re.compile(r"[0-9]+|[A-Za-z]|[()+*/= -]",re.ASCII)

def input_pair(s):
    if not isinstance(s,str) or not 0<len(s)<=230 or "".join(PRINTED.findall(s))!=s:
        raise Unsupported("transcription")
    ts=[q for q in NORM.findall(s) if q!=" "]
    vars={t for t in ts if t.isalpha()}
    if len(vars)!=1:raise Unsupported("one_variable")
    mapped=["x" if a in vars else a for a in ts]
    def gap(a,b):
        return ((a.isdigit() or a in ("x",")")) and b in ("x","(")) or (a==")" and b.isdigit())
    out=[]
    for k,t in enumerate(mapped):
        if k and gap(mapped[k-1],t):out.append("*")
        out.append(t)
    return "".join(mapped),"".join(out)


def verify(rows):
    doc=[]
    for row in rows:
        k,r,g=row["id"],row["raw"],row["key"]
        if g.startswith("EXCLUDE_"):
            doc.append(dict(id=k,exclude=g));continue
        raw,norm=input_pair(r)
        want,codes=oracle(norm,None)
        status=want[1]
        numerics=want[4]
        if (g=="ALL" and status!=2 or g=="NONE" and status!=1 or g not in ("ALL","NONE")
                and (status!=0 or numerics!=(Fraction(g),))):
            raise ValueError(f"{k}: source key and independent exact calculation disagree")
        doc.append(dict(id=k,raw=raw,normalized=norm,reference=want,programs=codes,expected=status))
    return doc


def determine(doc,seed,stack):
    p,*s=load_stack(stack,seed)
    f=stack/f"neural-unary-rational-v1-{seed}-step400.npz"
    m=SignRole().eval();m.load_state_dict(public_model(f)[0]);q=m.compiled()
    groups={};fail={};clk=perf_counter()
    for row in doc:
        if "exclude" in row:continue
        src=row["id"][0];st=row["expected"]
        for field in ("raw","normalized"):
            out=solve_signed(row[field],p,q,*s)
            by=groups.setdefault(field,Counter())
            z=actual(out);truth=row["reference"]
            by["n"]+=1;by[src+".n"]+=1;by[f"{st}.n"]+=1
            answered=z[1] in (0,1,2)
            equivalent=z[0:2]==truth[0:2] and z[4]==truth[4]
            if answered:by["answered"]+=1
            if equivalent:by["answer_exact"]+=1;by[src+".answer_exact"]+=1;by[f"{st}.answer_exact"]+=1
            full=z==truth and out["programs"]==row["programs"]
            if full:by["full_certificate"]+=1
            else:fail.setdefault(field,[]).append([row["id"],z[0],z[1],bool(answered),bool(equivalent)])
    return dict(groups=groups,fail=fail,wall_seconds=perf_counter()-clk)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--seal",action="store_true");p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--out",type=Path);p.add_argument("--threads",type=int,default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));a=p.parse_args()
    if not 0<a.inputs.stat().st_size<15000:p.error("unexpected fixture size")
    data=json.loads(a.inputs.read_text())
    if [v["id"] for v in data]!=[f"G{i:02}" for i in range(1,51)]+[f"F{i:02}" for i in range(1,31)]:p.error("unexpected fixture rows")
    d=verify(data)
    h=dict(n=len(d),fixture_sha256=sha256(a.inputs.read_bytes()).hexdigest(),
           typed_public_reference=hash_doc([q.get("reference",q.get("exclude")) for q in d]))
    if a.seal:print(json.dumps(h,indent=2))
    else:
        if a.seed is None or a.out is None:p.error("--seed and --out required")
        t=process_time();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
        r=dict(seal=h,seed=a.seed,**determine(d,a.seed,a.stack),cpu_seconds=process_time()-t)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(r))

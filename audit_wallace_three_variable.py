"""Evaluate frozen learned 3×3 arithmetic on independently transcribed textbook rows."""
import argparse
import ast
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import re
from time import process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_fraction_free_gauss import actual,exact_against
from audit_learned_rational_input import hash_doc
from fraction_free_gauss import fraction_free
from portable_optimizer import public_model
from train_gauss_three import GaussGates,arrs


def vector(text,names):
    rs=text.replace(" ","")
    rs=re.sub(r"(?<=\d)(?=[a-z])","*",rs)
    x=ast.parse(rs,mode="eval").body
    def visit(t):
        if isinstance(t,ast.Name) and t.id in names:return tuple(F(c==t.id) for c in names)+(F(0),)
        if isinstance(t,ast.Constant) and type(t.value) is int:return (F(0),)*3+(F(t.value),)
        if isinstance(t,ast.UnaryOp) and isinstance(t.op,(ast.UAdd,ast.USub)):
            k=-1 if isinstance(t.op,ast.USub) else 1
            return tuple(k*z for z in visit(t.operand))
        if isinstance(t,ast.BinOp):
            a,b=visit(t.left),visit(t.right)
            if isinstance(t.op,ast.Add):return tuple(u+v for u,v in zip(a,b))
            if isinstance(t.op,ast.Sub):return tuple(u-v for u,v in zip(a,b))
            if isinstance(t.op,ast.Mult):
                if not any(a[:3]):return tuple(a[3]*v for v in b)
                if not any(b[:3]):return tuple(b[3]*u for u in a)
        raise ValueError("not in worksheet transcription contract")
    return visit(x)


def prepare(rows,raw):
    x=[]
    for q in rows:
        names=tuple(sorted(set(re.findall("[a-z]",",".join(q["rows"])))))
        if len(names)!=3 or len(q["rows"])!=3:raise ValueError("wrong scope")
        z=[]
        for r in q["rows"]:
            a,b=(vector(t,names) for t in r.split("="))
            z.append(tuple(a[j]-b[j] for j in range(3))+(b[3]-a[3],))
        result=exact_against(z,16,True)
        k=result[1]
        if q["answer"]=="none":good=k[0]==1
        elif q["answer"]=="line":good=k[0] in (2,3,4)
        else:good=k[0]==0 and tuple(v[3] for v in k[4])==tuple(F(w) for w in q["answer"].split(","))
        if not good:raise ValueError("author key mismatch at "+str(q["id"]))
        x.append((z,exact_against(z,8,True),result))
    return dict(n=len(x),fixture_sha256=sha256(raw).hexdigest(),typed_reference_sha256=hash_doc(x)),x


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--out",type=Path)
    p.add_argument("--seal",action="store_true");a=p.parse_args()
    raw=a.input.read_bytes();rows=json.loads(raw)
    if [q["id"] for q in rows]!=list(range(1,29)):p.error("wrong edition rows")
    h,x=prepare(rows,raw)
    if a.seal:print(json.dumps(h,indent=2))
    else:
        if a.seed is None or a.out is None:p.error("--seed and --out required")
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);c=process_time()
        m=GaussGates().eval()
        m.load_state_dict(public_model(a.stack/f"neural-gauss-three-v1-unit_first-{a.seed}-step520.npz")[0])
        _,b,ar,*_=load_stack(a.stack,a.seed);p=(b,ar,*m.compiled())
        counts={};bad=[]
        for j,(q,lo,hi) in enumerate(x,1):
            u=arrs(q,8)
            for mode,w,pt,ref in (("narrow",8,None,lo),("fixed16",16,None,hi),("adaptive",8,16,hi)):
                g=actual(fraction_free(*(u if w==8 else arrs(q,16)),*p,promote_to=pt));s=g[1][0]
                z=counts.setdefault(mode,Counter())
                z["n"]+=1;z["exact"]+=int(g==ref);z[str(s)]+=1
                if g!=ref:bad.append([j,mode,s])
        r=dict(seal=h,seed=a.seed,counts=counts,errors=bad,cpu_seconds=process_time()-c)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(r))

"""External, evaluation-only annotation of the standalone Wallace algebra worksheets."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_affine_system_graph import real,truth
from audit_learned_rational_input import hash_doc
from audit_rational_system_input import independent
from learned_rational_system_input import run_input
from portable_optimizer import public_model
from train_discrete_linear_system import SystemGates
from train_math_adjacency import Adjacency
from train_unary_rational import SignRole

SCOPE=re.compile(r"[0-9]+|[xy()+*/= -]",re.ASCII)


def reference_notation(raw):
    """Independent scoring-only ASCII adjacency expansion."""
    s=raw.replace(" ","")
    # The visual transcription already made fraction grouping explicit.
    tokens=SCOPE.findall(s)
    if "".join(tokens)!=s or s.count("=")!=1:raise ValueError("transcription")
    out=[]
    for i,c in enumerate(tokens):
        if i:
            a=tokens[i-1]
            if ((a.isdigit() or a in ("x","y",")")) and c in ("x","y","(")) or (a==")" and c.isdigit()):
                out.append("*")
        out.append(c)
    return "".join(out)


def seal(rows,rawfile):
    ids=[f"S{i:02}" for i in range(1,41)]+[f"E{i:02}" for i in range(1,35)]
    if [z["id"] for z in rows]!=ids:raise ValueError("edition/rows")
    ref=[]
    for q in rows:
        ex=tuple(reference_notation(s) for s in q["raw"])
        t=truth(tuple(tuple(independent(s) for s in eq.split("=")) for eq in ex))
        if t[0]!="system":raise ValueError("out of scope")
        k=q["key"]
        if isinstance(k,list):expect=0;sol=tuple(Fraction(x) for x in k)
        elif k in ("none","line"):expect={"none":1,"line":2}[k];sol=None
        else:raise ValueError("unknown published key")
        if expect!=t[1] or sol is not None and t[4][5]!=sol:
            raise ValueError(f"independent equation and edition key disagree for {q['id']}")
        ref.append((ex,t))
    return dict(n=len(rows),transcription_sha256=sha256(rawfile).hexdigest(),oracle_sha256=hash_doc(ref)),ref


def stack(seed,root):
    a,u,m=(Adjacency().eval(),SignRole().eval(),SystemGates().eval())
    ns=(f"neural-math-adjacency-v1-{seed}-step440.npz",f"neural-unary-rational-v1-{seed}-step400.npz",
        f"neural-discrete-system-v1-{seed}-step420.npz")
    for n,v in zip(ns,(a,u,m)):
        w,c=public_model(root/n)
        if c["seed"]!=seed:raise ValueError("wrong seed")
        v.load_state_dict(w)
    ps,b,ar,g,*_=load_stack(root,seed)
    return a.compiled(),ps,u.compiled(),b,ar,g,*m.compiled()


def audit(rows,ref,models):
    c=Counter();miss=[]
    for q,(ex,expected) in zip(rows,ref):
        z=run_input(q["raw"],*models)
        got=real(z["cert"]) if z["cert"] is not None else None
        c["n"]+=1;c[q["id"][0]+".n"]+=1;c[f"rank{expected[1]}.n"]+=1
        c["notation_exact"]+=int(z.get("explicit")==ex)
        if got==expected and z.get("explicit")==ex:
            c["full_exact"]+=1;c[q["id"][0]+".full_exact"]+=1;c[f"rank{expected[1]}.full_exact"]+=1
        else:miss.append([q["id"],z["stage"],z["status"],expected[0],expected[1]])
        if got is not None and expected[1]==got[1] and expected[4][5]==got[4][5]:c["answer_exact"]+=1
    return dict(counts=c,miss=miss)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--out",type=Path)
    p.add_argument("--seal",action="store_true");a=p.parse_args()
    if not 0<a.inputs.stat().st_size<=25000:p.error("fixture too large")
    raw=a.inputs.read_bytes();rows=json.loads(raw);s,k=seal(rows,raw)
    if a.seal:print(json.dumps(s,indent=2))
    else:
        if a.seed is None or a.out is None:p.error("--seed and --out required")
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);t=perf_counter();c=process_time()
        q=dict(seal=s,seed=a.seed,**audit(rows,k,stack(a.seed,a.stack)),wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(q,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(q))

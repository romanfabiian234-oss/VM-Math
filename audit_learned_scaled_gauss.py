"""Offline differential audit of learned pivot transfer and complete bounded solve traces."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import numpy as np
import torch

from audit_adaptive_rational_input import load_stack
from audit_learned_rational_input import hash_doc
from learned_scaled_gauss import gauss
from portable_optimizer import public_model
from scaled_pivot_controller import PivotModel
from train_signed_register_route import arrays
from train_value_support_verifier import atom


def records(p):
    """Fresh exact systems: triangular or mixed, scoped singular and explicit fractions."""
    r=Random(7868119)
    out=[]
    for n in range(2,7):
        for j in range(15):
            a=[[Q(r.randrange(-7,8),1 if j%3 else r.randrange(1,4)) if k>=i else Q(0)
                for k in range(n)] for i in range(n)]
            for i in range(n):
                if not a[i][i]:a[i][i]=Q(-1)
            sol=[Q(r.randrange(-3,5),1 if j%4 else 2) for k in range(n)]
            a=[x+[sum(c*s for c,s in zip(x,sol))] for x in a];g="unique"
            if j%5 in (1,2):
                a[-1]=[2*q for q in a[0]];g="infinite"
                if j%5==2:a[-1][-1]+=1;g="none"
            for k in range(n-1):
                # A distinct full row combination of the still-untouched
                # adjacent equation keeps the true status and solution space.
                fac=r.choice((-2,-1,1,2));a[k]=[u+fac*v for u,v in zip(a[k],a[k+1])]
            r.shuffle(a)
            perm=list(range(n));r.shuffle(perm);a=[tuple(row[k] for k in (*perm,n)) for row in a]
            out.append((f"{n}x{n}:{g}",tuple(a)))
    seal=None
    if p:
        raw=p.read_bytes();xs=json.loads(raw)
        if [q["id"] for q in xs]!=list(range(29,33)):raise ValueError("source issues")
        for x in xs:
            a=tuple(tuple(map(Q,s)) for s in x["a"])
            if len(a)!=4 or any(len(q)!=5 for q in a):raise ValueError("wallace scope")
            y=reference(a)
            if y[0]!="unique" or [r[-1] for r in y[-1]]!=x["answer"]:raise ValueError("verified keys disagree")
            out.append(("wallace_evaluation_only",a))
        seal=sha256(raw).hexdigest()
    return out,seal


def reference(rows):
    """Exact independent oracle. No use on the learned inference path."""
    n=len(rows);a=[list(r) for r in rows];idx=[];journal=[];trace=[]
    def snap(c,k,r):journal.append((c,k,r,tuple(map(tuple,a))))
    for c in range(n):
        rank=len(idx);active=[i for i in range(rank,n) if a[i][c]]
        z=next((i for i in active if abs(a[i][c])==1),active[0] if active else -1)
        trace.append((c,z))
        if z<0:continue
        if z!=rank:a[z],a[rank]=a[rank],a[z];snap(c,"swap",z)
        k=a[rank][c]
        if k!=1:a[rank]=[x/k for x in a[rank]];snap(c,"normalize",rank)
        for i in range(n):
            if i==rank or not a[i][c]:continue
            d=a[i][c];a[i]=[x-d*y for x,y in zip(a[i],a[rank])];snap(c,"eliminate",i)
        idx.append(c)
    rank=len(idx);wit=next((i for i,x in enumerate(a) if x[-1] and not any(x[:-1])),None)
    free=tuple(i for i in range(n) if i not in idx)
    return ("none" if wit is not None else "infinite" if rank<n else "unique",rank,rank+int(wit is not None),
            tuple(idx),free,wit,trace,journal,tuple(map(tuple,a)))


def packed(a,w=24):
    n=len(a);c=tuple((int(q<0),abs(q.numerator),q.denominator) for row in a for q in row)
    s,num,d,_=arrays(w,[(c,())])
    return s.reshape(n,n+1),num.reshape(n,n+1,w),d.reshape(n,n+1,w)


def unpack(x):
    s,n,d=x;w=n.shape[-1]
    z=lambda x:sum(int(b)<<(w-i-1) for i,b in enumerate(x))
    return tuple(tuple(Q((-1 if si else 1)*z(ni),z(di)) for si,ni,di in zip(a,b,c)) for a,b,c in zip(s,n,d))


def compare(x):
    if x["final"] is None:return None
    j=[(c,k,i,unpack(z)) for c,k,i,z in x["records"]]
    return (x["status"],x["rank"],x["augmented_rank"],tuple(x["pivot_columns"]),x["free_columns"],x["witness"],
            x["pivots"],j,unpack(x["final"]))


def run(a,rows,h):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);c=process_time()
    _,b,ar,*_=load_stack(a.stack,a.seed)
    states={};reports={};digests={}
    for kind,p in (("dense",a.dense),("recurrent",a.recurrent)):
        st,cfg=public_model(p)
        if (cfg.get("seed"),cfg.get("mode"))!=(a.seed,kind):raise ValueError("model not from matched seed")
        m=PivotModel().eval();m.load_state_dict(st);states[kind]=m.selector(kind);digests[kind]=sha256(p.read_bytes()).hexdigest()
    for kind,sel in states.items():
        groups={};bad=[]
        for i,(g,source) in enumerate(rows):
            ref=reference(source);z=gauss(*packed(source),b,ar,sel)
            got=compare(z);same=got==ref
            out=groups.setdefault(g,Counter());out["n"]+=1;out["complete_trace_exact"]+=int(same);out["status_exact"]+=int(z["status"]==ref[0])
            out["learned_primitive_dispatches"]+=z["calls"];out[z["status"]]+=1
            if not same:bad.append(dict(index=i,family=g,status=z["status"],expected=ref[0],failure=z["failure"],pivots=z["pivots"]))
        # Bound check independently of the normal width. A failure may not
        # expose a final rank/solution or mutate the caller's bit arrays.
        n=4;u=tuple(tuple(map(Q,x)) for x in ((1,3,0,0,3),(3,0,0,0,0),(0,0,1,0,0),(0,0,0,1,0)))
        ux=packed(u,2);copies=tuple(t.copy() for t in ux)
        overflow=gauss(*ux,b,ar,sel)
        reports[kind]=dict(groups=groups,errors=bad,narrow=dict(status=overflow["status"],failure=overflow["failure"],
             no_final=overflow["final"] is None,inputs_unchanged=all(np.array_equal(x,y) for x,y in zip(ux,copies))))
    atom(a.out,dict(seed=a.seed,seal=h,weights=digests,results=reports,cpu_seconds=process_time()-c))
    print(json.dumps({m:{k:[z.get("complete_trace_exact",0),z["n"]] for k,z in v["groups"].items()} for m,v in reports.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--wallace",type=Path);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    for k in ("out","dense","recurrent"):p.add_argument("--"+k,type=Path)
    p.add_argument("--seal",action="store_true");a=p.parse_args()
    d,s=records(a.wallace);h=dict(total=len(d),public_input_seal=hash_doc(d),wallace_fixture=s)
    if a.seal:print(json.dumps(h))
    elif any(q is None for q in (a.seed,a.out,a.dense,a.recurrent)):p.error("missing paths")
    else:run(a,d,h)

"""Sealed offline end-to-end audit of the two trained typed equation stages."""
import argparse
import torch
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

from affine_equation_runtime import solve_graphs
from audit_dmath_integer_router import load_backend
from portable_optimizer import public_model
from train_affine_tree_gate import AffineGate, as_values, encoding, reference
from train_four_op_register import Gate4
from train_linear_route import LinearRoute


def side(m,k,d,b,reverse):
    leaves=(None,F(k),F(m),F(d),F(b))
    steps=((0,0,1),(2,2,5),(3,6,3),(0,4,7)) if not reverse else ((2,0,2),(2,1,2),(0,5,6),(3,7,3),(0,8,4))
    return leaves,steps


def cases():
    r=Random(49188250)
    for i in range(72):
        m,d=r.choice([-3,-2,-1,1,2,3]),r.choice([1,2,3])
        k,b=r.randint(-7,7),r.randint(-7,7)
        l=side(m,k,d,b,False)
        x=side(m+1,k,d,b,True) if i%3==0 else side(m,k,d,b+(i%3==1),True)
        yield (l,x) if i%2 else (x,l)
    for i in range(24):
        ok=side(2,i,3,i-7,bool(i%2))
        lx=(None,F(0),F(3))
        bad=(lx,(((2,0,0),(1,3,3)) if i%3==0 else ((3,2,0),) if i%3==1 else ((3,2,1),)))
        yield (bad,ok) if i%2 else (ok,bad)


def key(row):
    out=[]
    for name,side_graph in zip(("left","right"),row):
        status,idx,tr,end=reference(side_graph)
        out.append((status,idx,tr,end))
        if status!="ok":return name,status,out,None,None
    (a0,b0),(a1,b1)=[v[3] for v in out]
    a,b=a0-a1,b1-b0
    branch=0 if a else 1 if b else 2
    return "terminal",branch,out,(a,b),(b/a,None) if a else None


def canonical(value):
    if isinstance(value,F):return [value.numerator,value.denominator]
    if isinstance(value,(tuple,list)):return [canonical(x) for x in value]
    return value


def hash_doc(o):
    return sha256(json.dumps(canonical(o),separators=(",",":")).encode()).hexdigest()


def measure(stack,seed,rows,keys):
    af,ma,li=AffineGate().eval(),Gate4().eval(),LinearRoute().eval()
    names=(f"neural-affine-tree-gate-v1-{seed}-step410.npz",f"neural-four-op-register-v1-{seed}-step380.npz",f"neural-linear-route-v2-{seed}-step400.npz")
    meta=[]
    for model,name in zip((af,ma,li),names):
        w,v=public_model(stack/name);model.load_state_dict(w);meta.append(v)
    sums={n:sha256((stack/n).read_bytes()).hexdigest() for n in names}
    if any(v["seed"]!=seed for v in meta) or any(v["arithmetic_sha256"]!=sums[names[1]] for v in (meta[0],meta[2])):
        raise ValueError("checkpoint mismatch")
    if any(sha256((stack/n).read_bytes()).hexdigest()!=s for n,s in meta[1]["backend_weights"].items()):
        raise ValueError("math stack mismatch")
    b=load_backend(stack,seed);q=ma.compiled();g=af.compiled();s,z=li.compiled()
    hits=0;by={};mismatches=[];begin=perf_counter()
    for i,((p,r),label) in enumerate(zip(rows,keys)):
        got=solve_graphs(encoding(p),encoding(r),b,q,g,s,z)
        traces=[(f["status"],f["node"],[(a,as_values(v)) for a,v in f["records"]],as_values(f["value"])) for f in got["graphs"]]
        ab=result=None
        if got["solved"] is not None:
            status,sg,n,d,idx,res=got["solved"]
            ab=as_values(tuple(k[0] for k in res))
            if status[0]==0:result=(*as_values((sg,n,d)),None)
        correct=(got["stage"],got["status"],traces,ab,result)==label
        hits+=int(correct)
        k=str(label[1]);by[k]=[by.get(k,[0,0])[0]+int(correct),by.get(k,[0,0])[1]+1]
        if not correct:mismatches.append(i)
    return dict(seed=seed,total=len(rows),full_exact=hits,by_status=by,mismatches=mismatches,wall_seconds=perf_counter()-begin,weights_sha256=sums)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal",action="store_true");p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--out",type=Path)
    args=p.parse_args();torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);rows=list(cases());keys=[key(r) for r in rows]
    seal=dict(n=len(rows),input_sha256=hash_doc(rows),reference_sha256=hash_doc(keys))
    if args.seal:print(json.dumps(seal,indent=2))
    else:
        if args.seed is None or args.out is None:p.error("--seed and --out required")
        v=dict(seal=seal,**measure(args.stack,args.seed,rows,keys))
        args.out.parent.mkdir(parents=True,exist_ok=True);q=args.out.with_suffix(".tmp")
        q.write_text(json.dumps(v,indent=2)+"\n");q.replace(args.out)
        print(json.dumps(v))

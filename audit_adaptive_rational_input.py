"""Frozen analytic comparison of fixed and adaptive register width policies."""
import argparse
from pathlib import Path
import json
from random import Random
from time import perf_counter,process_time

import torch

from adaptive_rational_input import solve_width
from audit_learned_rational_input import independent_side, panel, hash_doc
from audit_dmath_integer_router import load_backend
from portable_optimizer import public_model
from train_affine_tree_gate import reference, as_values, AffineGate
from train_four_op_register import Gate4
from train_linear_route import LinearRoute
from vm_math_affine_neural_expression import parser_for


def fresh():
    d=[]
    r=Random(87705547)
    for _ in range(24):
        a,b,c,dn=(r.randint(2,19) for t in range(4))
        d.append(("fits",f"{a}*(x+{b})/{c} = {dn}/{c}",None))
    for j in range(16):
        a=r.randrange(14000,23000)
        b=r.randrange(5,13)
        d.append(("recoverable", f"x/{b}/2={a}",None) if j%2 else
                  ("recoverable", f"{a}*{b}*x=31",None))
    for i in range(8):
        v=r.randrange(42000,55000)
        d.append(("beyond",f"x/31={v}",None) if i%2 else
                 ("beyond",f"x*{v}*{v}=3",None))
    d.extend(("semantic_refusal",x,None) for x in (
        "x*x-(x*x)=0", "x=4/(x+2)", "1/(7-7)=x", "(4+2)*x=4/(x+2)",
        "x/0=0", "x+x=x*x", "1/(x-x)=x", "(x-x)*x=x*x",
    ))
    d.extend(("lexical_refusal",x,y) for x,y in (
        ("x = 65536",("right","literal_bound")),("x = (2",("right","incomplete")),
        ("2x = 7",("left","adjacent_atom")),("x = -2",("right","unary_or_missing_atom")),
    ))
    prior=panel()
    d.extend(("old_control",prior[i][1],None) for i in (22,46,64))
    return d


def fits(q,w):
    return abs(q.numerator).bit_length()<=w and q.denominator.bit_length()<=w


def ideal(eq,w,early):
    if early:return early[0],early[1],[],None,None
    cert=[]
    for side,text in zip(("left","right"),eq.split("=")):
        g,_=independent_side(text)
        row=reference(g,width=w);cert.append(row)
        if row[0]!="ok":return side,row[0],cert,None,None
    (a0,b0),(a1,b1)=[c[-1] for c in cert]
    a,b=a0-a1,b1-b0
    if not fits(a,w):return "terminal",-3,cert,(None,None),None
    if not fits(b,w):return "terminal",-3,cert,(a,None),None
    k=0 if a else 1 if b else 2
    if k!=0:return "terminal",k,cert,(a,b),None
    q=b/a
    return ("terminal",0,cert,(a,b),(q,)) if fits(q,w) else ("terminal",-3,cert,(a,b),None)


def actual(z):
    out=z["result"];tr=[];ab=sol=None
    if out is not None:
        tr=[(f["status"],f["node"],[(a,as_values(v)) for a,v in f["records"]],as_values(f["value"])) for f in out["graphs"]]
        if out["solved"] is not None:
            status,sg,n,d,_,res=out["solved"]
            ab=as_values(tuple(k[0] for k in res))
            if status[0]==0:sol=as_values((sg,n,d))
    return z["stage"],z["status"],tr,ab,sol


def load_stack(stack,seed):
    m=Gate4().eval();f=AffineGate().eval();l=LinearRoute().eval()
    for t,n in ((m,f"neural-four-op-register-v1-{seed}-step380.npz"),(f,f"neural-affine-tree-gate-v1-{seed}-step410.npz"),
                (l,f"neural-linear-route-v2-{seed}-step400.npz")):
        t.load_state_dict(public_model(stack/n)[0])
    return parser_for({37:7,83:23}[seed]),load_backend(stack,seed),m.compiled(),f.compiled(),*l.compiled()


def compute(rows, keys, run):
    ms={}; retried={};errors=[]; last={}; elapsed={}
    modes=((16,16),(20,20),(16,20))
    for mode in modes:elapsed[str(mode)]=0
    for i,((group,eq,_),(short,long)) in enumerate(zip(rows,keys)):
        for mode in modes[i%3:]+modes[:i%3]:
            start,end=mode;t=perf_counter()
            got=run(eq,start=start,limit=end)
            elapsed[str(mode)]+=perf_counter()-t
            expected=short if end==16 else long
            proposed_retry=mode==(16,20) and short[1] in ("overflow",-3)
            did_retry=len(got["attempts"])==2
            key=f"{start}->{end}:{group}"
            hit=actual(got)==expected and proposed_retry==did_retry
            ms.setdefault(key,[0,0]);ms[key][0]+=int(hit);ms[key][1]+=1
            if did_retry:retried[group]=retried.get(group,0)+1
            if not hit:errors.append([i,list(mode)])
            if mode==(16,20):
                s=str(got["status"]);last[s]=last.get(s,0)+1
    return dict(groups=ms,retried=retried,errors=errors,final_states=last,wall_seconds_by_mode=elapsed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal",action="store_true");p.add_argument("--threads",type=int,default=1)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--out",type=Path)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));a=p.parse_args()
    rows=fresh();keys=[(ideal(eq,16,ref),ideal(eq,20,ref)) for _,eq,ref in rows]
    h=dict(n=len(rows),inputs=hash_doc(rows),keys=hash_doc(keys))
    if a.seal:print(json.dumps(h,indent=2))
    else:
        if a.seed is None or a.out is None:p.error("--seed and --out required")
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
        c=process_time();f=load_stack(a.stack,a.seed)
        out=dict(seal=h,seed=a.seed,**compute(rows,keys,lambda eq,**kw:solve_width(eq,*f,**kw)),cpu_seconds=process_time()-c)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(out,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(out))

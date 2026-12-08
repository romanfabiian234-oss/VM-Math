"""Independent reference for equations combining the learned syntax and arithmetic."""
import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
import random
from statistics import median
from time import perf_counter,process_time

import torch

from vm_math_affine_neural_demo import model_for
from vm_math_affine_neural_equation import equation_program,run,solve
from vm_math_affine_neural_expression import parser_for


EDGES=["x+1=0","x*x=4","x=x","x*x=3","x/0=1","x/x=1","x*(x-1)=0",
       "(x+1)/(x+1)=1","(x-x)*(x/0)=0","0*x=0","x+1=x","(x/2)+3=11"]


def ref(code):
    r,s=[ast.parse(x,mode="eval").body for x in code.split("=")]
    def fn(z,x):
        if isinstance(z,ast.Constant):
            if type(z.value) is not int or not 0<=z.value<=30:raise ValueError("reference input")
            return z.value
        if isinstance(z,ast.Name) and z.id=="x":return x
        if not isinstance(z,ast.BinOp):raise ValueError("reference operator")
        a,b=fn(z.left,x),fn(z.right,x)
        if a is None or b is None or (isinstance(z.op,ast.Div) and b==0):return None
        if isinstance(z.op,ast.Add):return (a+b)%31
        if isinstance(z.op,ast.Sub):return (a-b)%31
        if isinstance(z.op,ast.Mult):return a*b%31
        if isinstance(z.op,ast.Div):return next(t for t in range(31) if b*t%31==a)
        raise ValueError("reference operator")
    eq=[];bad=[]
    for x in range(31):
        a,b=fn(r,x),fn(s,x)
        if a is None or b is None:bad.append(x)
        elif a==b:eq.append(x)
    status={0:"undefined" if len(bad)==31 else "none",1:"unique",31:"all"}.get(len(eq),"multiple")
    return dict(status=status,roots=eq,excluded=bad)


def cohort(seed,n,style):
    rng=random.Random(seed)
    frames={
        "linear":("(x*{0}+{1})/({2}+1)={3}","({0}*(x+{1}))+{2}=({3}*x)"),
        "nonlinear":("(x+{0})*(x-{1})={2}","(x*x+x*{0})/(x+{1})={2}"),
        "rational":("({0}+x)/(x-{1})=({2}-x)/(x+{3})","1/(x-{0})+1/(x+{1})={2}"),
    }
    seen=set();r=[]
    while len(r)<n:
        x=[rng.randrange(31) for _ in range(4)]
        s=frames[style][len(r)%2].format(*x)
        if s not in seen:
            seen.add(s);r.append(s)
    return r


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    t,cpu=perf_counter(),process_time()
    net,archive=model_for(a.seed);syntax=parser_for(a.parser_seed)
    out={}
    for name,rows in (("edges",EDGES),("linear",cohort(71931,90,"linear")),
                      ("nonlinear",cohort(88119,90,"nonlinear")),("rational",cohort(21712,90,"rational"))):
        prog=[equation_program(s,syntax) for s in rows];gold=[ref(s) for s in rows]
        fast,f=solve(net,prog,True);basic,b=solve(net,prog,False)
        record=dict(rows=len(rows),exact=sum(x==y for x,y in zip(fast,gold,strict=True)),
            exact_without_sharing=sum(x==y for x,y in zip(basic,gold,strict=True)),
            plans_agree=sum(x==y for x,y in zip(fast,basic,strict=True)),states=Counter(x["status"] for x in gold),
            shared=f,ordinary=b,raw_inputs_sha256=sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest())
        if name=="rational":
            time={"shared":[],"ordinary":[]}
            for i in range(5):
                for mode in ((True,False) if i%2==0 else (False,True)):
                    before=perf_counter();solve(net,prog,mode)
                    if i:time["shared" if mode else "ordinary"].append(perf_counter()-before)
            record["timings"]=time
            record["median_seconds"]={k:median(v) for k,v in time.items()}
        out[name]=record
    invalid=["x","x==2","x+1=2=3","y=2","0=0","x=31","x=1**2","x=(1","-x=0"]
    bad=run(json.dumps(invalid).encode(),a.seed,a.parser_seed,a.threads)
    return dict(seed=a.seed,parser_seed=a.parser_seed,archive_sha256=archive,cohorts=out,
                invalid_total=len(invalid),invalid_rejected=sum(x["status"]=="invalid" for x in bad["results"]),
                wall_seconds=perf_counter()-t,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--parser-seed",type=int,choices=(7,23),required=True)
    p.add_argument("--threads",type=int,default=2)
    print(json.dumps(audit(p.parse_args()),indent=2,allow_nan=False))

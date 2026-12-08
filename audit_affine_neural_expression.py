"""Independent Python AST audit of learned-parser plus neural-arithmetic execution."""
import argparse
import ast
from hashlib import sha256
import json
import random
from statistics import median
from time import perf_counter,process_time

import torch

from learned_syntax import render
from vm_math_affine_neural_demo import model_for
from vm_math_affine_neural_expression import compiled,execute_trees,parser_for,run


OP={ast.Add:"+",ast.Sub:"-",ast.Mult:"*",ast.Div:"/"}
ODDS="+-*/"


def oracle(s):
    def walk(z):
        if isinstance(z,ast.Constant) and type(z.value) is int and 0<=z.value<31:
            return z.value,[("number",str(z.value))]
        if not isinstance(z,ast.BinOp) or type(z.op) not in OP:raise ValueError("unexpected AST reference")
        a,ap=walk(z.left);b,bp=walk(z.right)
        op=OP[type(z.op)]
        if a is None or b is None or (op=="/" and b==0):v=None
        elif op=="+":v=(a+b)%31
        elif op=="-":v=(a-b)%31
        elif op=="*":v=a*b%31
        else:v=next(w for w in range(31) if b*w%31==a)
        return v,ap+bp+[("binary",op)]
    return walk(ast.parse(s,mode="eval").body)


def generated(seed,count,lengths,chain):
    r=random.Random(seed)
    def tree(n):
        if not n:return r.randrange(0,31)
        k=r.choice((0,n-1)) if chain else r.randrange(n)
        return r.choice(ODDS),tree(k),tree(n-1-k)
    out=set();rows=[]
    while len(rows)<count:
        s=render(tree(lengths[len(rows)%len(lengths)]),r)
        if len(s)<170 and s not in out:
            rows.append(s);out.add(s)
    return rows


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    started,cpu=perf_counter(),process_time()
    syntax=parser_for(a.parser_seed)
    net,h=model_for(a.seed)
    scores={}
    specs={"nested":(598217,320,(3,5,7,9,11,13),False),
           "long_chains":(35117,320,(9,11,13,14),True),
           "edges":["0*0","1-2","30*30+2","17/(30+1)","((2+4)*0)+10","3/(7-7)","30*(30/(10-10))"]}
    for key,spec in specs.items():
        rows=generated(*spec) if isinstance(spec,tuple) else spec
        gold=[oracle(s) for s in rows]
        predicted=[compiled(s,syntax) for s in rows]
        flat,counts=execute_trees(net,predicted)
        sequential,serial=execute_trees(net,predicted,batched=False)
        equal=sum(x==y for x,y in zip(flat,sequential,strict=True))
        scores[key]=dict(rows=len(rows),program_correct=sum(p==r[1] for p,r in zip(predicted,gold,strict=True)),
                         scheduled_agreement=equal,defined=sum(r[0] is not None for r in gold),
                         correct=sum(v["value"]==r[0] and v["status"]==("defined" if r[0] is not None else "undefined")
                                     for v,r in zip(flat,gold,strict=True)),batched=counts,serial=serial,
                         inputs_sha256=sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest())
        if key=="nested":
            latency={"serial":[],"batched":[]}
            for _ in range(5):
                order=("serial","batched") if _%2==0 else ("batched","serial")
                for m in order:
                    t=perf_counter();execute_trees(net,predicted,batched=m=="batched")
                    if _>0:latency[m].append(perf_counter()-t)
            scores[key]["median_runtime_seconds"]={k:median(v) for k,v in latency.items()}
            scores[key]["runtime_seconds"]=latency
    invalid=["+3","1**2","1//2","()","2(3)","31+0","(1+5","1 2","２+1","01+2"]
    cases=run(a.seed,a.parser_seed,json.dumps(invalid).encode(),a.threads)
    rejected=sum(r["status"]=="invalid" for r in cases["results"])
    return dict(seed=a.seed,parser_seed=a.parser_seed,archive_sha256=h,scores=scores,invalid_total=len(invalid),
                invalid_rejected=rejected,wall_seconds=perf_counter()-started,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--parser-seed",type=int,choices=(7,23),required=True)
    p.add_argument("--threads",type=int,default=2)
    print(json.dumps(audit(p.parse_args()),indent=2,allow_nan=False))

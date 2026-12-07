"""Scratch pointer rankers for arithmetic syntax, with and without a scope mask."""
import argparse
import ast
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import random
import re
import resource
import time

import numpy as np

from expression_eval import execute,parse,Unsupported

OPS="+-*/"
PREC={"+":1,"-":1,"*":2,"/":2}
TOKEN=re.compile(r"\d{1,3}|[()+*/-]")
ASTOPS={ast.Add:"+",ast.Sub:"-",ast.Mult:"*",ast.Div:"/"}


def tree(r,n,chain=False):
    if n==0:return r.randrange(1,15)
    k=(0 if r.randrange(2)==0 else n-1) if chain else r.randrange(n)
    return r.choice(OPS),tree(r,k,chain),tree(r,n-1-k,chain)


def render(t,r,parent=None,right=False):
    if isinstance(t,int):return str(t)
    o,a,b=t
    s=render(a,r,o,False)+o+render(b,r,o,True)
    if parent is not None and (PREC[o]<PREC[parent] or PREC[o]==PREC[parent] and right or r.random()<.28):
        return "("+s+")"
    return s


def generation(seed,n,widths,chain=False):
    r=random.Random(seed)
    return [render(tree(r,widths[i%len(widths)],chain),r) for i in range(n)]


def unwrap(ts):
    while len(ts)>2 and ts[0]=="(" and ts[-1]==")":
        d=0
        root=True
        for i,t in enumerate(ts):
            d+=int(t=="(")-int(t==")")
            if d==0 and i<len(ts)-1:
                root=False
                break
        if not root:break
        ts=ts[1:-1]
    return ts


def choices(ts,mode):
    d=0
    opt=[]
    for i,t in enumerate(ts):
        if t=="(":d+=1
        elif t==")":d-=1
        elif t in OPS:
            if mode!="scope" or d==0:
                x=np.zeros(7,np.float32)
                x[OPS.index(t)]=1
                x[4]=i/max(1,len(ts)-1)
                if mode=="depth":
                    x[5]=d/7
                    x[6]=d*d/49
                opt.append((i,x))
        if d<0 or d>20:raise Unsupported("unbalanced")
    if d:raise Unsupported("unbalanced")
    return opt


def row(s,mode):
    node=ast.parse(s,mode="eval").body
    if not isinstance(node,ast.BinOp):raise ValueError("expected operator")
    op=ASTOPS[type(node.op)]
    matches=list(TOKEN.finditer(s))
    pos=[i for i,m in enumerate(matches)
         if node.left.end_col_offset <= m.start() < node.right.col_offset and m[0]==op]
    if len(pos)!=1:raise ValueError("reference root")
    opts=choices([m[0] for m in matches],mode)
    exact=[x for i,x in opts if i==pos[0]]
    if len(exact)!=1:raise ValueError("reference omitted")
    return [exact[0]-x for i,x in opts if i!=pos[0]]


def train(source,mode,seed):
    X=np.asarray([z for s in source for z in row(s,mode)],np.float32)
    w=np.random.default_rng(seed).normal(0,.1,7).astype(np.float32)
    start=time.perf_counter()
    for _ in range(240):
        z=np.clip(X@w,-25,25)
        g=1/(1+np.exp(z))
        w+=.9*((X.T@g)/len(X)-.0005*w)
    return w,time.perf_counter()-start


def program(text,w,mode):
    tokens=TOKEN.findall(text)
    if "".join(tokens)!=text or not 1<=len(tokens)<=110:
        raise Unsupported("input")
    def visit(ts,level):
        ts=unwrap(ts)
        if len(ts)==1 and ts[0].isdigit():
            return [("number",ts[0])]
        if level>16:
            raise Unsupported("depth")
        opt=choices(ts,mode)
        if not opt:
            raise Unsupported("no_split")
        i,_=max(opt,key=lambda p:float(p[1]@w))
        return visit(ts[:i],level+1)+visit(ts[i+1:],level+1)+[("binary",ts[i])]
    return visit(tokens,0)


def measure(rows,w,mode):
    d=Counter(n=len(rows))
    for s in rows:
        gold=parse(s)
        try:guess=program(s,w,mode)
        except Unsupported:
            d["refused"]+=1
            continue
        d["exact_program"]+=int(gold==guess)
        try:y=execute(gold,Q)
        except ArithmeticError:
            d["reference_undefined"]+=1
            continue
        try:p=execute(guess,Q)
        except ArithmeticError:
            d["prediction_undefined"]+=1
            continue
        d["answer_exact"]+=int(y==p)
    return d


def run(out,ck):
    t=time.process_time()
    train_rows=generation(4926,780,(2,3,4))
    studies={
        "familiar":generation(51121,240,(2,3,4)),
        "larger_mix":generation(81857,240,(6,7,8,9)),
        "larger_chain":generation(92919,240,(8,9,10),True),
    }
    arr={}
    res={}
    for seed in (7,23,41):
        for mode in ("flat","depth","scope"):
            w,wall=train(train_rows,mode,seed)
            key=f"s{seed}_{mode}"
            arr[key]=w
            res[key]={"train_wall_s":wall}
    np.savez_compressed(ck,**arr)
    with np.load(ck,allow_pickle=False) as f:
        for key,x in res.items():
            x["panels"]={label:measure(r,f[key],key.split("_")[1]) for label,r in studies.items()}
    out.write_text(json.dumps({"runs":res,"train_rows":len(train_rows),"cpu_s":time.process_time()-t,
      "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)

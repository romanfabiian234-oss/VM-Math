"""Connect the checked learned syntax parser and learned modular register."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

from bracket_certificate import cert
from certified_learned_syntax import build,rank_certificate
from expression_eval import Unsupported
from vm_math_affine_neural_demo import model_for


ROOT=Path(__file__).resolve().parent
WEIGHTS={"learned-syntax.npz":"7bd98f1aa1da9ee125d72ae238799dc729f3cdc3b66620febcc2e3deacecc01f",
         "learned-bracket-state.npz":"1f978aa9cbbc4e9bd57212b38b42e09f5155e8d33419d459d8bf3cb6c311dad4"}
OPS={"+":0,"-":1,"*":2,"/":3}
LEX=re.compile(r"[0-9]+|x|[()+*/-]|[ \t\n\r]+")


def normal_form(s,*,variable=False):
    if not isinstance(s,str) or len(s)>330 or not s.isascii():
        raise Unsupported("input_bound")
    tokens=LEX.findall(s)
    if "".join(tokens)!=s:raise Unsupported("token")
    n=0;depth=0;expect=True;out=[]
    for z in tokens:
        if z.isspace():continue
        n+=1
        if n>110:raise Unsupported("token_bound")
        if z.isdigit():
            if not expect or len(z)>2 or int(z)>=31 or str(int(z))!=z:
                raise Unsupported("literal_or_adjacent")
            expect=False
        elif z=="x":
            if not variable or not expect:raise Unsupported("variable_not_allowed")
            expect=False
            z="31"  # private parse-tree placeholder; never sent to arithmetic
        elif z=="(":
            if not expect:raise Unsupported("implicit_mul")
            depth+=1
            if depth>18:raise Unsupported("nesting_bound")
        elif z==")":
            if expect or depth<=0:raise Unsupported("close")
            depth-=1
        else:
            if expect:raise Unsupported("binary_op_expected")
            expect=True
        out.append(z)
    if expect or depth:raise Unsupported("incomplete")
    return "".join(out)


def parser_for(seed=7):
    values=[]
    for f,k in (("learned-syntax.npz",f"s{seed}_scope"),("learned-bracket-state.npz",str(seed))):
        p=ROOT/"checkpoints"/f
        if p.stat().st_size>16*1024 or sha256(p.read_bytes()).hexdigest()!=WEIGHTS[f]:
            raise ValueError("learned parser checkpoint hash mismatch")
        with np.load(p,allow_pickle=False) as z:values.append(z[k].copy())
    rank,scope=values
    if not (rank_certificate(rank,110)["safe"] and cert(scope,64)["safe"]):
        raise ValueError("parser certificate does not pass")
    return rank,scope


def compiled(s,syntax):
    return build(normal_form(s),*syntax,max_len=110)


def scheduled(programs,share=False):
    values=[];levels=defaultdict(list);roots=[];memo={}
    for prog in programs:
        stack=[]
        for tag,value in prog:
            i=len(values)
            if tag=="number":
                k=("leaf",int(value))
                if share and k in memo:
                    stack.append(memo[k]);continue
                values.append(int(value));item=(0,i)
            elif tag=="binary" and value in OPS and len(stack)>=2:
                b=stack.pop();a=stack.pop()
                k=("binary",OPS[value],a[1],b[1])
                if share and k in memo:
                    stack.append(memo[k]);continue
                depth=1+max(a[0],b[0])
                values.append(None);levels[depth].append((i,a[1],b[1],OPS[value]));item=(depth,i)
            else:raise ValueError("compiled program not a proper typed tree")
            if share:memo[k]=item
            stack.append(item)
        if len(stack)!=1:raise ValueError("compiled program has no unique root")
        roots.append(stack[0][1])
    return values,levels,roots


@torch.inference_mode()
def execute_trees(net,programs,*,batched=True,share=False):
    values,levels,roots=scheduled(programs,share)
    if not batched:
        order=[(task,) for task in sorted((row for grp in levels.values() for row in grp),key=lambda r:r[0])]
    else:
        order=[task for depth in sorted(levels) for task in
               (levels[depth][i:i+256] for i in range(0,len(levels[depth]),256))]
    counts={"calls":0,"neural_nodes":0,"undefined_nodes":0}
    for group in order:
        inputs=[]
        for i,l,r,op in group:
            a,b=values[l],values[r]
            if a is None or b is None or (op==3 and b==0):
                counts["undefined_nodes"]+=1
                continue
            inputs.append((i,a,op,b))
        if not inputs:continue
        x,o,k=torch.tensor([row[1:] for row in inputs]).T.contiguous()
        y=net(x,o[:,None],k[:,None],"hard-indexed").argmax(-1).flatten().tolist()
        for (i,*_),v in zip(inputs,y,strict=True):values[i]=v
        counts["calls"]+=1;counts["neural_nodes"]+=len(inputs)
    return [{"value":values[i],"status":"defined" if values[i] is not None else "undefined"} for i in roots],counts


def run(seed,parser_seed,payload,threads):
    torch.set_num_threads(threads)
    if len(payload)>64*1024:raise ValueError("input limit 64 KiB")
    s=json.loads(payload)
    if not isinstance(s,list) or not 1<=len(s)<=128:raise ValueError("input must be an array of 1 to 128 expressions")
    syntax=parser_for(parser_seed)
    good=[];ix=[];result=[None]*len(s)
    for j,text in enumerate(s):
        try:good.append(compiled(text,syntax));ix.append(j)
        except Unsupported as e:result[j]={"status":"invalid","reason":str(e)}
    net,archive=model_for(seed)
    hits,count=execute_trees(net,good)
    for j,r in zip(ix,hits,strict=True):result[j]=r
    return dict(schema="vm-math-neural-expression-mod31-v1",modulus=31,archive_sha256=archive,
                parser_seed=parser_seed,results=result,batches=count)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",help="path with JSON array of expressions, or - for stdin")
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--parser-seed",type=int,choices=(7,23,41),default=7)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    a=p.parse_args()
    try:
        if a.input=="-":payload=sys.stdin.buffer.read(64*1024+1)
        else:
            with Path(a.input).open("rb") as f:payload=f.read(64*1024+1)
        print(json.dumps(run(a.seed,a.parser_seed,payload,a.threads),allow_nan=False))
    except (OSError,ValueError) as e:
        print(str(e),file=sys.stderr);raise SystemExit(2) from None

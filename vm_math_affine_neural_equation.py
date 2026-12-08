"""Finite learned-arithmetic equation solving over mod 31 using explicit search."""
import argparse
import json
from pathlib import Path
import sys

import torch

from certified_learned_syntax import build
from expression_eval import Unsupported
from vm_math_affine_neural_demo import model_for
from vm_math_affine_neural_expression import execute_trees,normal_form,parser_for


def equation_program(s,syntax):
    if not isinstance(s,str) or s.count("=")!=1 or len(s)>400:
        raise Unsupported("one_equation")
    arms=tuple(build(normal_form(z,variable=True),*syntax,max_len=110) for z in s.split("="))
    if not any(t==("number","31") for p in arms for t in p):
        raise Unsupported("one_variable_x_required")
    return arms


def solve(net,equations,share=True):
    programs=[]
    for eq in equations:
        for x in range(31):
            for arm in eq:
                programs.append([("number",str(x)) if p==("number","31") else p for p in arm])
    out,ledger=execute_trees(net,programs,share=share)
    results=[]
    for i in range(len(equations)):
        pair=out[62*i:62*(i+1)]
        roots=[];excluded=[]
        for x,(a,b) in enumerate(zip(pair[::2],pair[1::2],strict=True)):
            if a["value"] is None or b["value"] is None:excluded.append(x)
            elif a["value"]==b["value"]:roots.append(x)
        state=("undefined" if len(excluded)==31 else "none" if not roots else
               "unique" if len(roots)==1 else "all" if len(roots)==31 else "multiple")
        results.append(dict(status=state,roots=roots,excluded=excluded))
    return results,ledger


def run(payload,seed,parser_seed,threads):
    torch.set_num_threads(threads)
    if len(payload)>64*1024:raise ValueError("input exceeds 64 KiB")
    data=json.loads(payload)
    if not isinstance(data,list) or not 1<=len(data)<=32:
        raise ValueError("input must be an array of 1 to 32 equations")
    syntax=parser_for(parser_seed)
    good=[];idx=[];ans=[None]*len(data)
    for i,s in enumerate(data):
        try:good.append(equation_program(s,syntax));idx.append(i)
        except Unsupported as e:ans[i]=dict(status="invalid",reason=str(e))
    net,archive=model_for(seed)
    res,counts=solve(net,good)
    for i,out in zip(idx,res,strict=True):ans[i]=out
    return dict(schema="vm-math-neural-equation-mod31-v1",modulus=31,archive_sha256=archive,
                parser_seed=parser_seed,results=ans,neural_work=counts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",help="JSON file or - for stdin")
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--parser-seed",type=int,choices=(7,23,41),default=7)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    a=p.parse_args()
    try:
        if a.input=="-":raw=sys.stdin.buffer.read(64*1024+1)
        else:
            with Path(a.input).open("rb") as f:raw=f.read(64*1024+1)
        print(json.dumps(run(raw,a.seed,a.parser_seed,a.threads),allow_nan=False))
    except (OSError,ValueError) as e:
        print(str(e),file=sys.stderr);raise SystemExit(2) from None

"""Independent Python AST and rational expression certificates, strictly offline."""
import argparse
import ast
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter, process_time

import torch

from audit_affine_equation import key, hash_doc
from audit_dmath_integer_router import load_backend
from expression_eval import Unsupported
from learned_rational_input import solve_infix
from portable_optimizer import public_model
from train_affine_tree_gate import AffineGate, as_values
from train_four_op_register import Gate4
from train_linear_route import LinearRoute
from vm_math_affine_neural_expression import compiled, normal_form, parser_for
from certified_learned_syntax import build


def panel():
    rows = []
    r = Random(4051085)
    for i in range(64):
        a,b,c,d = r.randint(2,18),r.randint(1,11),r.randint(3,31),r.randint(1,12)
        body = (
            f"{a}*(x+{b})/{c}-{d}-{d-1}",
            f"({b}*x-{d})/({a}+{c})",
            f"{a}-(x/{b}-{d})/{c}",
            f"({a}+{b})*(x-{d})/{c}-{d}",
        )[i%4]
        if i%4 == 0: rhs=f"{a}*x/{c}+({a}*{b})/{c}-{d}-{d-1}"
        elif i%4 == 1: rhs=f"{b}*x/({a}+{c})-({d}+1)/({a}+{c})"
        elif i%4 == 2: rhs=f" {400+i}/{a} - {c}/{d} "
        else: rhs=f"({a}+{b})*(x-{d})/{c}/2"
        rows.append(("supported",f"{body} = {rhs}" if i%2==0 else f"{rhs} = {body}",None))
    rows.extend(("supported",e,None) for e in (
        "x/3/2 = 32768/32767", "3-(x-(4-2))=3", "x/(360/12)=1", "x/2 - x/2 = 0",
        "65535*x*2=0","0=x/(3-3)","x*x-x*x=1","1=(2+3)/(x+7)",
        "x=x-7-2-1", "x=12/(6/(2*3))", "1001*(x+2)=2002", "(12-2*x)/(1+3)=0",
    ))
    for i in range(12):
        bad=(f"x*({i}+x)",f"{i}/(x+2)",f"({i}+x)/(2-2)")[i%3]
        rows.append(("supported",f"{bad} = {i}" if i%2==0 else f"{i} = {bad}",None))
    for e,stage,reason in (
        ("2x=7","left","adjacent_atom"),("00=x","left","literal"),("x = 65536","right","literal_bound"),
        ("x = 7^2","right","token"),("x = 2(x+1)","right","implicit_multiply"),
        ("(x+2 = 7","left","incomplete"),("x = 2)","right","close"),
        ("x == 3","format","equation_bound"),("","format","equation_bound"),
        ("x = 7 + ","right","incomplete"),("y = 1","left","token"),
        ("x = 1 + (2 +) ","right","close"),
    ): rows.append(("format",e,(stage,reason)))
    for e,stage in (("-x=2","left"),("x=-2","right"),("x=1+-2","right"),("x=-(4+2)","right"),
                    ("x = 2++1","right"),("+3+x=3","left"),("2*x/(-3)=1","left"),("x = +(+2)","right")):
        rows.append(("unary",e,(stage,"unary_or_missing_atom")))
    return rows


def independent_side(s):
    roots=ast.parse(s.strip(),mode="eval").body
    leaf=[];ops=[]
    def visit(node):
        if isinstance(node,ast.Name) and node.id=="x":
            q=None
        elif isinstance(node,ast.Constant) and type(node.value) is int:
            q=F(node.value)
        elif isinstance(node,ast.BinOp):
            op={ast.Add:(0,"+"),ast.Sub:(1,"-"),ast.Mult:(2,"*"),ast.Div:(3,"/")}[type(node.op)]
            return (*visit(node.left),*visit(node.right),("binary",op[1]))
        else:
            raise ValueError("invalid held AST")
        here=str(len(leaf));leaf.append(q)
        return (("number",here),)
    code=visit(roots)
    stack=[]
    for kind,val in code:
        if kind=="number":
            stack.append(int(val))
        else:
            right=stack.pop();left=stack.pop()
            stack.append(len(leaf)+len(ops))
            ops.append(("+-*/".index(val),left,right))
    return ((tuple(leaf),tuple(ops)),code)


def make_keys(rows):
    out=[]
    for group,eq,ref in rows:
        if group=="supported":
            graphs,codes=zip(*(independent_side(q) for q in eq.split("=")))
            out.append((key(graphs),codes))
        else:out.append(ref)
    return out


def measure(stack,seed,rows,refs):
    parser_seed={37:7,83:23}[seed]
    ma,af,li=Gate4().eval(),AffineGate().eval(),LinearRoute().eval()
    for model,name in zip((ma,af,li),(f"neural-four-op-register-v1-{seed}-step380",
                         f"neural-affine-tree-gate-v1-{seed}-step410",f"neural-linear-route-v2-{seed}-step400")):
        model.load_state_dict(public_model(stack/(name+".npz"))[0])
    b=load_backend(stack,seed);p=parser_for(parser_seed); ar=ma.compiled(); route=af.compiled(); sel,ter=li.compiled()
    groups={}; bad=[]; old=0; trees=0; exact_programs=0; t=perf_counter();cpu=process_time()
    for i,((group,eq,_),expected) in enumerate(zip(rows,refs)):
        z=solve_infix(eq,p,b,ar,route,sel,ter)
        if group=="supported":
            ref,programs=expected
            tree=z["result"]; traces=[];ab=sol=None
            if tree is not None:
                traces=[(f["status"],f["node"],[(a,as_values(v)) for a,v in f["records"]],as_values(f["value"])) for f in tree["graphs"]]
                if tree["solved"] is not None:
                    status,sg,n,d,_,res=tree["solved"]
                    ab=as_values(tuple(k[0] for k in res))
                    if status[0]==0:sol=(*as_values((sg,n,d)),None)
            exact_programs+=sum(j==k for j,k in zip(z["programs"],programs))
            trees+=2
            correct=(z["stage"],z["status"],traces,ab,sol)==ref and z["programs"]==programs
            for s in eq.split("="):
                try: build(normal_form(s,variable=True),*p)
                except Unsupported:continue
                old+=1
        else:correct=(z["stage"],z["status"])==expected and z["result"] is None
        entry=groups.setdefault(group,[0,0]);entry[0]+=int(correct);entry[1]+=1
        if not correct:bad.append(i)
    return dict(seed=seed,parser_seed=parser_seed,groups=groups,old_sides_admitted=old,all_sides=trees,
                learned_programs_exact=exact_programs,fail_rows=bad,wall_seconds=perf_counter()-t,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--seal",action="store_true")
    p.add_argument("--threads",type=int,default=1);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--out",type=Path)
    a=p.parse_args();rows=panel();keys=make_keys(rows)
    seal=dict(n=len(rows),inputs=hash_doc(rows),keys=hash_doc(keys))
    if a.seal:print(json.dumps(seal,indent=2))
    else:
        if a.seed is None or a.out is None:p.error("--seed and --out required")
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
        result=dict(seal=seal,**measure(a.stack,a.seed,rows,keys))
        a.out.parent.mkdir(parents=True,exist_ok=True)
        tmp=a.out.with_suffix(".tmp");tmp.write_text(json.dumps(result,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(result))

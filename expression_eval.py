"""Bounded rational arithmetic on externally supplied expressions; never evals input."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import math
import operator
import re
import resource
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

PREFIX=re.compile(r"^(?:what is (?:the value of )?|calculate |evaluate |work out )",re.I)
ALLOWED=re.compile(r"[0-9.+*/() \t-]+\Z")
LITERAL=re.compile(r"(?:\d{1,24}(?:\.\d{0,24})?|\.\d{1,24})\Z")
OPS={ast.Add:("+",operator.add),ast.Sub:("-",operator.sub),ast.Mult:("*",operator.mul),
     ast.Div:("/",operator.truediv),ast.Pow:("**",operator.pow)}
REVERSE={key:fn for key,fn in OPS.values()}


class Unsupported(Exception):
    pass


def parse(question, *, variable=None, bindings=(), functions=()):
    if not isinstance(question,str) or not 1<=len(question)<=384:
        raise Unsupported("length")
    source=PREFIX.sub("",question.strip()).rstrip("?").strip()
    if source.endswith(".") and not source.endswith(".."):
        # A prose terminator versus '7.' has the same numerical effect.
        source=source[:-1].rstrip()
    names=set(bindings) | ({variable} if variable is not None else set())
    function_names=set(functions)
    if any(not isinstance(n,str) or not re.fullmatch(r"[a-z]",n) for n in names|function_names) or names&function_names:
        raise Unsupported("variable")
    if not ALLOWED.fullmatch(source.translate(str.maketrans({n:"0" for n in names|function_names}))):
        raise Unsupported("unsupported_characters")
    try:
        tree=ast.parse(source,mode="eval").body
    except (SyntaxError,ValueError) as e:
        raise Unsupported("syntax") from e
    tokens=[]
    def emit(node,depth):
        if depth>24 or len(tokens)>=112:
            raise Unsupported("program_bound")
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            literal=ast.get_source_segment(source,node)
            if not literal or not LITERAL.fullmatch(literal):
                raise Unsupported("literal")
            tokens.append(("number",literal))
        elif isinstance(node,ast.Name) and node.id in names:
            tokens.append(("variable",node.id))
        elif (isinstance(node,ast.Call) and isinstance(node.func,ast.Name)
              and node.func.id in function_names and len(node.args)==1 and not node.keywords):
            emit(node.args[0],depth+1)
            tokens.append(("call",node.func.id))
        elif isinstance(node,ast.UnaryOp) and type(node.op) in (ast.UAdd,ast.USub):
            emit(node.operand,depth+1)
            tokens.append(("unary","-" if isinstance(node.op,ast.USub) else "+"))
        elif isinstance(node,ast.BinOp) and type(node.op) in OPS:
            emit(node.left,depth+1);emit(node.right,depth+1)
            tokens.append(("binary",OPS[type(node.op)][0]))
        else:
            raise Unsupported("syntax_node")
    emit(tree,0)
    if len(tokens)>112:
        raise Unsupported("program_bound")
    return tokens


def execute(program,number,*,substitute=None,apply=None):
    stack=[]
    for kind,value in program:
        if kind=="number":
            x=number(value)
        elif kind=="variable":
            if substitute is None:
                raise Unsupported("unbound_variable")
            x=substitute
        elif kind=="call":
            if apply is None:
                raise Unsupported("unbound_function")
            x=apply(value,stack.pop())
        elif kind=="unary":
            x=stack.pop()
            x=-x if value=="-" else x
        else:
            b,a=stack.pop(),stack.pop()
            if value=="**" and (not -20<=b<=20 or b!=int(b)):
                raise Unsupported("power_bound")
            x=REVERSE[value](a,b)
        if isinstance(x,Fraction):
            if max(x.numerator.bit_length(),x.denominator.bit_length())>3072:
                raise Unsupported("number_bound")
        elif not math.isfinite(x):
            raise Unsupported("number_bound")
        stack.append(x)
    return stack[0]


def summarize(files,mode):
    rows={}
    seen=set()
    ct,wt=time.process_time(),time.perf_counter()
    for b in files:
        for entry in json.loads(b)["rows"]:
            m=entry["row"]
            index=entry["row_idx"]
            if index in seen or m["module"]!="arithmetic__mixed":
                raise ValueError("overlap or unexpected source module")
            seen.add(index)
            s=rows.setdefault(m["difficulty"],Counter())
            s["total"]+=1
            try:
                g=Fraction(m["answer"])
                p=parse(m["question"])
                answer=execute(p,mode)
            except (Unsupported,ArithmeticError,ValueError) as e:
                s["missed"]+=1
                s["reason_"+(e.args[0] if isinstance(e,Unsupported) else type(e).__name__)]+=1
                continue
            correct=(answer==g) if mode is Fraction else math.isclose(answer,float(g),rel_tol=1e-10,abs_tol=1e-10)
            s["correct" if correct else "wrong"]+=1
            if mode is float and Fraction(answer)==g:
                s["exact_float"]+=1
            s["program_ops"]+=sum(k!="number" for k,_ in p)
    return {"by_split":{k:dict(v) for k,v in rows.items()},"cpu_s":time.process_time()-ct,"wall_s":time.perf_counter()-wt}


def cancellation():
    """Independently known residuals after cancellation; not from the external split."""
    counts=Counter()
    for j in range(1,81):
        big=10**15+71*j
        num,den=j*37+1,10**7+17*j
        if j%2:
            q=f"({big}+{num}/{den})-{big}"
        else:
            q=f"{big}-({big}+{num}/{den})"
        g=Fraction(num if j%2 else -num,den)
        p=parse(q)
        counts["n"]+=1
        counts["fraction_correct"]+=execute(p,Fraction)==g
        counts["float_correct_tolerance"]+=math.isclose(execute(p,float),float(g),rel_tol=1e-10,abs_tol=1e-10)
    return dict(counts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pages",nargs=4,type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    files=[f.read_bytes() for f in args.pages]
    doc={"pages":[{"sha256":hashlib.sha256(b).hexdigest(),
        "first_idx":json.loads(b)["rows"][0]["row_idx"],"last_idx":json.loads(b)["rows"][-1]["row_idx"]} for b in files],
         "fraction":summarize(files,Fraction),"float_control":summarize(files,float),
         "constructed_cancellation":cancellation(),
         "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
    args.out.write_text(json.dumps(doc,indent=2)+"\n")


if __name__=="__main__":
    main()

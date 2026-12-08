"""Lexical role transducer for explicit unary and binary signs, with bounded replay."""
import numpy as np

from affine_equation_runtime import solve_graphs
from expression_eval import Unsupported
from learned_rational_input import compile_side, LEX

LEAF, OPEN, CLOSE, PLUS, MINUS, MUL, DIV = range(7)
SKIP, ATOM_VALUE, BEGIN, END, BINARY, UNARY = range(6)
KINDS = {"(" : OPEN, ")" : CLOSE, "+" : PLUS, "-" : MINUS, "*" : MUL, "/" : DIV}
ALLOWED = ((), (LEAF,), (OPEN,), (CLOSE,), (PLUS, MINUS, MUL, DIV), (PLUS, MINUS))


def expand(text, policy):
    """Replay only the role selected by the trained transducer.

    Numeric values are never evaluated. A unary sign is represented as an
    explicit parenthesized operation on zero and the following atom/group.
    """
    if not isinstance(text,str) or not text.isascii() or not 0<len(text)<=230:
        raise Unsupported("input_bound")
    if policy.shape!=(2,7,2) or policy.dtype.kind not in "iu" or np.any((policy[:,:,0]>UNARY)|(policy[:,:,0]<0)|(policy[:,:,1]>1)|(policy[:,:,1]<0)):
        raise ValueError("invalid learned policy")
    tokens=LEX.findall(text)
    if "".join(tokens)!=text:raise Unsupported("token")
    needs=1
    pending=[0]*19
    level=0
    parts=[]
    logs=[]
    for z in tokens:
        if z.isspace():continue
        what=KINDS.get(z,LEAF)
        role,nxt=map(int,policy[needs,what])
        logs.append((needs,what,role,nxt))
        if what not in ALLOWED[role]:
            raise Unsupported("role")
        if role==UNARY:
            pending[level]+=1
            if pending[level]>6:
                raise Unsupported("unary_bound")
            parts.extend(("(0",z))
        elif role==BEGIN:
            level+=1
            if level>=len(pending):
                raise Unsupported("nesting_bound")
            parts.append(z)
        elif role==END:
            if level==0 or pending[level]:
                raise Unsupported("close")
            parts.append(z);level-=1
            parts.append(")"*pending[level]);pending[level]=0
        elif role==ATOM_VALUE:
            parts.append(z)
            parts.append(")"*pending[level]);pending[level]=0
        else:
            parts.append(z)
        needs=nxt
    if needs or level or pending[0]:raise Unsupported("incomplete")
    return "".join(parts),tuple(logs)


def solve_signed(equation, syntax, roles, backend, ar, gate, selector, terminal, *, width=16):
    if not isinstance(equation,str) or not 0<len(equation)<=461 or equation.count("=")!=1:
        return dict(stage="format",status="equation_bound",programs=(),roles=(),result=None)
    programs=[];classified=[];graphs=[]
    for side,text in zip(("left","right"),equation.split("=")):
        try:
            expanded,logs=expand(text,roles)
            graph,program=compile_side(expanded,syntax,width=width)
        except Unsupported as e:
            return dict(stage=side,status=str(e),programs=tuple(programs),roles=tuple(classified),result=None)
        graphs.append(graph);programs.append(program);classified.append(logs)
    q=solve_graphs(*graphs,backend,ar,gate,selector,terminal)
    return dict(stage=q["stage"],status=q["status"],programs=tuple(programs),roles=tuple(classified),result=q)

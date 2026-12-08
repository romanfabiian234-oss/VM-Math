"""Opt-in width replay on an explicit overflow, without re-parsing or quantizing."""
import numpy as np

from affine_equation_runtime import solve_graphs
from expression_eval import Unsupported
from learned_rational_input import compile_side


def solve_width(equation, syntax, backend, ar, gate, select, terminal, *, start=16, limit=20):
    if not all(type(w) is int for w in (start,limit)) or not 16<=start<=limit<=30:
        raise ValueError("bad width policy")
    if not isinstance(equation,str) or not 0<len(equation)<=661 or equation.count("=")!=1:
        return dict(stage="format",status="equation_bound",programs=(),result=None,attempts=())
    graphs=[];programs=[]
    for side,text in zip(("left","right"),equation.split("=")):
        try:
            g,code=compile_side(text,syntax,width=16)
        except Unsupported as e:
            return dict(stage=side,status=str(e),programs=tuple(programs),result=None,attempts=())
        graphs.append(g)
        programs.append(code)
    attempts=[]
    for w in (start,) if start==limit else (start,limit):
        widened=[]
        for t,s,n,d,nodes in graphs:
            pad=((0,0),(w-16,0))
            widened.append((t,s,np.pad(n,pad),np.pad(d,pad),nodes))
        q=solve_graphs(*widened,backend,ar,gate,select,terminal)
        attempts.append((w,q["stage"],q["status"]))
        if q["status"] not in (-3,"overflow"):
            break
    return dict(stage=q["stage"],status=q["status"],programs=tuple(programs),result=q,attempts=tuple(attempts))

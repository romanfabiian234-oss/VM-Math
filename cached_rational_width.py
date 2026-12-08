"""Reuse confirmed subtrees when an overflow forces wider rational registers."""
import numpy as np

from affine_equation_runtime import TAGS
from affine_tree_runtime import run_tree
from expression_eval import Unsupported
from learned_rational_input import compile_side
from linear_route_runtime import solve


def wide_graph(g,width):
    t,s,n,d,nodes=g
    pad=((0,0),(width-n.shape[1],0))
    return t,s,np.pad(n,pad),np.pad(d,pad),nodes


def terminal_graphs(certs,width,selector,terminal,backend,ar):
    v=[]
    for r in certs:
        s,n,d=r["value"]
        pad=((0,0),(width-n.shape[1],0))
        v.append((s,np.pad(n,pad),np.pad(d,pad)) if pad[-1][0] else (s,n,d))
    s,n,d=(np.concatenate(a,axis=0)[None] for a in zip(*v))
    return solve(TAGS,s,n,d,selector,terminal,backend,ar)


def solve_cached(equation,syntax,backend,ar,gate,select,terminal,*,start=16,limit=20,reuse=True):
    if not all(type(w) is int for w in (start,limit)) or not 16<=start<=limit<=30:
        raise ValueError("bad width policy")
    work={"tree_calls":0,"terminal_calls":0,"tree_cache_hits":0}
    if not isinstance(equation,str) or not 0<len(equation)<=661 or equation.count("=")!=1:
        return dict(stage="format",status="equation_bound",programs=(),result=None,attempts=(),work=work)
    graphs=[];programs=[]
    for name,text in zip(("left","right"),equation.split("=")):
        try:
            g,c=compile_side(text,syntax,width=16)
        except Unsupported as e:
            return dict(stage=name,status=str(e),programs=tuple(programs),result=None,attempts=(),work=work)
        graphs.append(g);programs.append(c)
    attempts=[];cache={}
    for w in (start,) if start==limit else (start,limit):
        history=[];solved=None
        for i,(name,g) in enumerate(zip(("left","right"),graphs)):
            if reuse and i in cache:
                z=cache[i];history.append(z);work["tree_cache_hits"]+=1
                continue
            work["tree_calls"]+=1
            z=run_tree(*wide_graph(g,w),backend,ar,gate)
            history.append(z)
            if z["status"]!="ok":
                stage,status=name,z["status"]
                break
            if reuse:cache[i]=z
        else:
            solved=terminal_graphs(history,w,select,terminal,backend,ar)
            work["terminal_calls"]+=1
            stage,status="terminal",int(solved[0][0])
        attempts.append((w,stage,status))
        if status not in ("overflow",-3):break
    out=dict(stage=stage,status=status,graphs=tuple(history),solved=solved)
    return dict(stage=stage,status=status,programs=tuple(programs),result=out,attempts=tuple(attempts),work=work)

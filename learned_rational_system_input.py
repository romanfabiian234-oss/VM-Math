"""Opt-in ASCII x/y system input using learned adjacency, unary and scope gates."""
import re

from affine_system_graph import system_graph
from expression_eval import Unsupported
from learned_math_adjacency import NUM,VAR,START,REFUSE,MULTIPLY,TOK
from learned_rational_input import compile_side
from learned_unary_rational import expand

LEX=re.compile(r"[0-9]+|[xy()+*/= -]",re.ASCII)


def explicit_xy(row,adjacency):
    if not isinstance(row,str) or not 0<len(row)<=460 or row.count("=")!=1:
        raise Unsupported("equation_bound")
    if not row.isascii():raise Unsupported("token")
    words=LEX.findall(row)
    if "".join(words)!=row:raise Unsupported("token")
    a=b=START
    out=[]
    for w in words:
        if w==" ":continue
        if w=="=":
            out.append(w);a=b=START;continue
        k=NUM if w.isdigit() else VAR if w in "xy" else TOK[w]
        role=int(adjacency[a,b,k])
        if role==REFUSE:raise Unsupported("ambiguous_adjacency")
        if role==MULTIPLY:out.append("*")
        out.append(w)
        a,b=b,k
    return "".join(out)


def graph_xy(side,syntax,role):
    # The parser only needs to identify an atom at a position. Preserve variable identity
    # in a separate ordered stream, including through the insertion of unary zero atoms.
    variables=[int(w=="y")+1 for w in side if w in "xy"]
    natural=side.replace("y","x")
    expanded,_=expand(natural,role)
    g,code=compile_side(expanded,syntax,width=16)
    tags=g[0].copy()
    m=tags.astype(bool)
    if m.sum()!=len(variables):raise Unsupported("variable_replay")
    tags[m]=variables
    return (tags,*g[1:]),code


def run_input(rows,adjacency,syntax,role,backend,ar,gate,classify,pivot):
    if not isinstance(rows,(list,tuple)) or len(rows)!=2:
        return dict(stage="notation",status="system_bound",cert=None)
    if adjacency.shape!=(7,7,7) or adjacency.dtype.kind not in "iu" or adjacency.min()<0 or adjacency.max()>REFUSE:
        raise ValueError("adjacency table")
    gg=[];program=[];src=[]
    for i,q in enumerate(rows):
        try:e=explicit_xy(q,adjacency)
        except Unsupported as err:return dict(stage=(i,"notation"),status=str(err),cert=None)
        src.append(e);side=[]
        for j,z in enumerate(e.split("=")):
            try:g,p=graph_xy(z,syntax,role)
            except Unsupported as err:return dict(stage=(i,("left","right")[j]),status=str(err),cert=None)
            side.append(g);program.append(p)
        gg.append(tuple(side))
    run=system_graph(tuple(gg),backend,ar,gate,classify,pivot)
    return dict(stage=run["stage"],status=run["status"],cert=run,explicit=tuple(src),programs=tuple(program))

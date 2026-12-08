"""Opt-in learned insertion of implicit multiplication for bounded ASCII algebra."""
import re

import numpy as np

from expression_eval import Unsupported
from learned_unary_rational import solve_signed

NUM,VAR,OPEN,CLOSE,OP,SLASH,START=range(7)
KEEP,MULTIPLY,REFUSE=range(3)
RX=re.compile(r"[0-9]+|[a-z]|[()+*/= -]",re.ASCII)
TOK={"+":OP,"-":OP,"*":OP,"/":SLASH,"(":OPEN,")":CLOSE}


def resolve(text,table,*,legacy_reason=False):
    if not isinstance(text,str) or not 0<len(text)<=440 or text.count("=")!=1:
        raise Unsupported("equation_bound")
    if not text.isascii():raise Unsupported("equation_bound" if legacy_reason else "token")
    if table.shape!=(7,7,7) or table.dtype.kind not in "iu" or np.any((table<0)|(table>REFUSE)):
        raise ValueError("invalid learned adjacency table")
    w=RX.findall(text)
    if "".join(w)!=text:raise Unsupported("token")
    vv={x for x in w if x.isalpha()}
    if len(vv)>1:raise Unsupported("multiple_variables")
    if len(vv)!=1:raise Unsupported("variable_missing")
    prior=older=START;out=[]
    for word in w:
        if word==" ":continue
        if word=="=":
            prior=older=START;out.append("=");continue
        if word.isdigit():k=NUM; spelling=word
        elif word.isalpha():k=VAR;spelling="x"
        else:k=TOK[word];spelling=word
        role=int(table[older,prior,k])
        if role==REFUSE:raise Unsupported("ambiguous_adjacency")
        if role==MULTIPLY:out.append("*")
        out.append(spelling)
        older,prior=prior,k
    return "".join(out)


def solve_notation(equation,adjacency,syntax,roles,backend,ar,gate,selector,terminal,*,legacy_reason=False):
    try:explicit=resolve(equation,adjacency,legacy_reason=legacy_reason)
    except Unsupported as e:
        return dict(stage="notation",status=str(e),programs=(),roles=(),result=None)
    out=solve_signed(explicit,syntax,roles,backend,ar,gate,selector,terminal)
    out["explicit"]=explicit
    return out

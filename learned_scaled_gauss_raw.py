"""Experimental learned bounded affine lowering with a variable-count-independent register layout."""
import re

import numpy as np

from affine_tree_runtime import REASONS
from discrete_fraction_runtime import presence
from discrete_linear_system import records
from four_op_register_runtime import execute
from expression_eval import Unsupported
from learned_math_adjacency import NUM,VAR,START,REFUSE,MULTIPLY,TOK
from learned_rational_input import compile_side
from learned_scaled_gauss import gauss
from learned_unary_rational import expand

TOKENS=re.compile(r"[0-9]+|[a-z()+*/= -]",re.ASCII)


def surface(row,variables,adj):
    if not isinstance(row,str) or not row.isascii() or not 0<len(row)<=360 or row.count("=")!=1:
        raise Unsupported("equation_bound")
    words=TOKENS.findall(row)
    if "".join(words)!=row:raise Unsupported("token")
    prev=last=START;out=[]
    for w in words:
        if w==" ":continue
        if w=="=":
            out.append(w);prev=last=START;continue
        if w.isdigit():kind=NUM
        elif w in variables:kind=VAR
        elif w in TOK:kind=TOK[w]
        else:raise Unsupported("unknown_variable")
        t=int(adj[prev,last,kind])
        if t==REFUSE:raise Unsupported("ambiguous_adjacency")
        if t==MULTIPLY:out.append("*")
        out.append(w);prev,last=last,kind
    return "".join(out)


def lower(expr,variables,parser,unary,width):
    identity={c:i+1 for i,c in enumerate(variables)}
    indices=[identity[x] for x in expr if x in identity]
    symbolic=expr.translate(str.maketrans({v:"x" for v in variables}))
    normalized,_=expand(symbolic,unary)
    g,_=compile_side(normalized,parser,width=width)
    kinds=g[0].copy();mask=kinds.astype(bool)
    if int(mask.sum())!=len(indices):raise Unsupported("variable_replay")
    kinds[mask]=indices
    return (kinds,*g[1:])


def programs(k):
    return (
        tuple((0,i,i+k) for i in range(k)),
        tuple((1,i,i+k) for i in range(k)),
        tuple((2,k-1,i+k) for i in range(k)),
        tuple((2,i,2*k-1) for i in range(k)),
        tuple((3,i,2*k-1) for i in range(k)),
    )


def packed_plan(lhs,rhs,plan,b,ar):
    spec=np.asarray(plan,dtype=np.int16)
    sig,num,den=(np.concatenate(x)[spec[:,1:]] for x in zip(lhs,rhs))
    instructions=np.zeros((len(spec),1,3),dtype=np.int16)
    instructions[:,0,0]=spec[:,0]
    instructions[:,0,2]=1
    a,n,d,ok,at,log=execute(sig,num,den,instructions,b,ar,trace=True)
    return (a,n,d),ok,at,log


def eval_graph(graph,dim,b,ar,route):
    kinds,s,n,d,nodes=graph
    k=dim+1;w=n.shape[-1];ones=np.zeros(w,dtype=np.uint8);ones[-1]=1;atoms=[];trace=[]
    p=programs(k);t=b[0]
    def out(status,j,z=None):return dict(status=status,index=j,value=z,trace=trace)
    for j,c in enumerate(kinds):
        x=np.zeros(k,dtype=np.uint8)
        y=np.zeros((k,w),dtype=np.uint8)
        q=np.repeat(ones[None],k,axis=0)
        if c:
            if not 0<c<k:return out("variable_replay",j)
            y[c-1]=ones
        else:
            if not presence(d[j:j+1],t)[0]:return out("zero_input_denominator",j)
            x[-1]=s[j];y[-1]=n[j];q[-1]=d[j]
        atoms.append((x,y,q))
    for j,(op,l,r) in enumerate(nodes):
        if not 0<=op<4 or not (0<=l<len(atoms) and 0<=r<len(atoms)):return out("invalid_node",j)
        L,R=atoms[l],atoms[r]
        def variable(a):return int(presence(a[1][:-1],t).any())
        gate=int(route[op,variable(L),variable(R),presence(R[1][-1:],t)[0]])
        if gate in REASONS:return out(REASONS[gate],j)
        z,ok,_,_=packed_plan(L,R,p[gate],b,ar)
        if not (ok==1).all():return out("overflow" if (ok==-3).any() else "arithmetic_error",j)
        atoms.append(z);trace.append((gate,z))
    return out("ok",None,atoms[-1])


def equations(rows,variables,adj,parser,unary,b,ar,route,select,*,width=24,
              max_size=6,promote_to=None,use_receipts=False):
    """Lower the restricted raw syntax, then optionally widen typed elimination.

    The affine graphs and residual rows always execute at width. Neither
    promotion nor receipt reuse retries raw parsing or graph arithmetic.
    """
    if type(max_size) is not int or not 2<=max_size<=8 or type(use_receipts) is not bool:
        raise ValueError("invalid raw system options")
    d=len(variables) if isinstance(variables,str) else 0;k=d+1
    if (not 2<=d<=max_size or len(set(variables))!=d or not re.fullmatch(r"[a-z]+",variables)
        or not isinstance(rows,(tuple,list)) or len(rows)!=d):
        return dict(status="system_bound",stage="notation",system=None,graph=[],row_trace=[],explicit=[])
    if (type(width) is not int or not 1<=width<=30 or
        (promote_to is not None and (type(promote_to) is not int or not width<=promote_to<=30)) or
        adj.shape!=(7,7,7) or
        adj.dtype.kind not in "iu" or np.any((adj<0)|(adj>2)) or route.shape!=(4,2,2,2) or
        route.dtype.kind not in "iu" or np.any((route<0)|(route>7))):
        raise ValueError("width or learned decisions out of contract")
    result=dict(status="pending",stage=None,system=None,graph=[],row_trace=[],explicit=[])
    rr=[]
    for i,row in enumerate(rows):
        result["stage"]=(i,"notation")
        try:z=surface(row,variables,adj)
        except Unsupported as e:result["status"]=str(e);return result
        result["explicit"].append(z);m=[]
        for tag,s in zip(("left","right"),z.split("=")):
            result["stage"]=(i,tag)
            try:g=lower(s,variables,parser,unary,width)
            except Unsupported as e:result["status"]=str(e);return result
            w=eval_graph(g,d,b,ar,route);result["graph"].append(w)
            if w["status"]!="ok":result["status"]=w["status"];return result
            m.append(w["value"])
        result["stage"]=(i,"residual")
        plan=tuple((1,q,q+k) for q in range(d))+((1,2*k-1,k-1),)
        z,ok,_,opaque=packed_plan(*m,plan,b,ar)
        result["row_trace"].append(records(opaque))
        if not (ok==1).all():result["status"]="overflow" if (ok==-3).any() else "arithmetic_error";return result
        rr.append(z)
    registers=tuple(np.stack(r) for r in zip(*rr))
    if use_receipts:
        from learned_gauss_width_shadow import gauss_receipt
        z=gauss_receipt(*registers,b,ar,select,cap=width if promote_to is None else promote_to,
                        max_size=max_size)
    else:
        z=gauss(*registers,b,ar,select,promote_to=promote_to,max_size=max_size)
    result.update(stage="system",status=z["status"],system=z)
    return result

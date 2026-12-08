"""Opt-in raw ASCII three-variable input to the verified learned arithmetic route."""
import re

import numpy as np

from affine_tree_runtime import REASONS
from discrete_fraction_runtime import presence
from discrete_linear_system import do,records
from expression_eval import Unsupported
from fraction_free_gauss import fraction_free
from learned_math_adjacency import NUM,VAR,START,REFUSE,MULTIPLY,TOK
from learned_rational_input import compile_side
from learned_unary_rational import expand

PAT=re.compile(r"[0-9]+|[xyz()+*/= -]",re.ASCII)
IDX={"x":1,"y":2,"z":3}
PLANS=(
 tuple((0,i,i+4) for i in range(4)),
 tuple((1,i,i+4) for i in range(4)),
 tuple((2,3,i+4) for i in range(4)),
 tuple((2,i,7) for i in range(4)),
 tuple((3,i,7) for i in range(4)),
)


def notation(row,adj):
    if not isinstance(row,str) or not 0<len(row)<=360 or row.count("=")!=1:
        raise Unsupported("equation_bound")
    if not row.isascii():raise Unsupported("token")
    words=PAT.findall(row)
    if "".join(words)!=row:raise Unsupported("token")
    x=y=START;out=[]
    for w in words:
        if w==" ":continue
        if w=="=":
            out.append(w);x=y=START;continue
        z=NUM if w.isdigit() else VAR if w in IDX else TOK[w]
        t=int(adj[x,y,z])
        if t==REFUSE:raise Unsupported("ambiguous_adjacency")
        if t==MULTIPLY:out.append("*")
        out.append(w);x,y=y,z
    return "".join(out)


def compile_four(expr,parser,unary,width=16):
    # Position-only syntax reuses one atom marker. Restore the original variable
    # identities without shifting any already-chosen operand pointer.
    ordering=[IDX[w] for w in expr if w in IDX]
    p=expr.replace("y","x").replace("z","x")
    normalized,_=expand(p,unary)
    g,post=compile_side(normalized,parser,width=width)
    tags=g[0].copy();p0=tags.astype(bool)
    if int(p0.sum())!=len(ordering):raise Unsupported("variable_replay")
    tags[p0]=ordering
    return (tags,*g[1:]),post


def four_graph(tags,s,n,d,nodes,b,ar,route):
    if (tags.ndim!=1 or tags.shape!=s.shape or n.ndim!=2 or n.shape!=d.shape or len(n)!=len(tags)
       or not 1<=n.shape[1]<=30 or len(n)>32 or len(nodes)>31 or not len(n)
       or tags.dtype.kind not in "iu" or np.any((tags<0)|(tags>3))
       or any(v.dtype.kind not in "biu" or np.any((v!=0)&(v!=1)) for v in (s,n,d))):
        raise ValueError("leaf contract")
    if route.shape!=(4,2,2,2) or route.dtype.kind not in "iu" or np.any((route<0)|(route>7)):
        raise ValueError("affine gate")
    w=n.shape[1];t=b[0];t.validate()
    one=np.zeros(w,dtype=np.uint8);one[-1]=1
    v=[];trace=[]
    for j,k in enumerate(tags):
        sg=np.zeros(4,dtype=np.uint8);a=np.zeros((4,w),dtype=np.uint8);c=np.repeat(one[None],4,axis=0)
        if k:a[k-1]=one
        else:
            if not presence(d[j:j+1],t)[0]:return dict(status="zero_input_denominator",index=j,trace=trace,value=None)
            a[3]=n[j];c[3]=d[j];sg[3]=s[j]
        v.append((sg,a,c))
    for i,(op,p,q) in enumerate(nodes):
        if not 0<=op<4 or not (0<=p<len(v) and 0<=q<len(v)):
            return dict(status="invalid_node",index=i,trace=trace,value=None)
        x,y=v[p],v[q]
        u,k=(int(presence(q[1][:3],t).any()) for q in (x,y))
        a=int(route[op,u,k,presence(y[1][3:],t)[0]])
        if a in REASONS:return dict(status=REASONS[a],index=i,trace=trace,value=None)
        z,code,_,_=do(*(np.concatenate(q) for q in zip(x,y)),PLANS[a],b,ar)
        if not(code==1).all():
            return dict(status="overflow" if (code==-3).any() else "arithmetic_error",index=i,trace=trace,value=None)
        v.append(z);trace.append((a,z))
    return dict(status="ok",index=None,value=v[-1],trace=trace)


def equations(rows,adj,parser,unary,b,ar,affine,select,decide,*,width=16):
    if not isinstance(rows,(tuple,list)) or len(rows)!=3:
        return dict(stage="notation",status="system_bound",graph=[],row_trace=[],system=None,explicit=[])
    if adj.shape!=(7,7,7) or adj.dtype.kind not in "iu" or np.any((adj<0)|(adj>2)):
        raise ValueError("adjacency decisions")
    gs=[];rr=[];ps=[];allrows=[];stage=None;status=None
    def result():
        return dict(stage=stage,status=status,graph=gs,row_trace=rr,system=None,explicit=ps)
    for i,eq in enumerate(rows):
        try:p=notation(eq,adj)
        except Unsupported as e:
            stage=(i,"notation");status=str(e);return result()
        ps.append(p);pairs=[]
        for j,term in enumerate(p.split("=")):
            stage=(i,"left" if j==0 else "right")
            try:l,_=compile_four(term,parser,unary,width=width)
            except Unsupported as e:status=str(e);return result()
            v=four_graph(*l,b,ar,affine);gs.append(v)
            if v["status"]!="ok":status=v["status"];return result()
            pairs.append(v["value"])
        row,st,_,rec=do(*(np.concatenate(z) for z in zip(*pairs)),[(1,0,4),(1,1,5),(1,2,6),(1,7,3)],b,ar)
        rr.append(records(rec))
        if not(st==1).all():
            stage=(i,"residual");status="overflow" if (st==-3).any() else "arithmetic_error";return result()
        allrows.append(row)
    final=fraction_free(*(np.stack(x) for x in zip(*allrows)),b,ar,select,decide)
    stage="system";status=final["trace"]["status"];out=result();out["system"]=final
    return out

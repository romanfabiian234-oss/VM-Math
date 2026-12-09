"""Direct AST mapping of finite source tests to exact ordered piecewise integrals."""
import argparse
import ast
import hashlib
import json
from fractions import Fraction as Q
from math import inf
from pathlib import Path

BLOB="7d0728095578b49480a1334857a1c237012d2534"
TARGETS={"test_piecewise1","test_piecewise_integrate1","test_piecewise_integrate1b"}
UNDEFINED="uncovered positive-length interval"


class Unsupported(ValueError):
    pass


def name(x,n):
    return isinstance(x,ast.Name) and x.id==n


def call(x,n):
    return isinstance(x,ast.Call) and name(x.func,n) and not x.keywords


def number(x):
    if isinstance(x,ast.Constant) and type(x.value) is int:
        return Q(x.value)
    if name(x,"oo"):
        return inf
    if isinstance(x,ast.UnaryOp) and isinstance(x.op,ast.USub):
        return -number(x.operand)
    if call(x,"Rational") and len(x.args)==2:
        return number(x.args[0])/number(x.args[1])
    raise Unsupported("number")


def multiply(a,b):
    d=[Q(0)]*(len(a)+len(b)-1)
    for i,v in enumerate(a):
        for j,w in enumerate(b):
            d[i+j]+=v*w
    return tuple(d)


def add(a,b):
    d=[Q(0)]*max(len(a),len(b))
    for i,v in enumerate(a):
        d[i]+=v
    for i,v in enumerate(b):
        d[i]+=v
    return tuple(d)


def condition(e):
    if isinstance(e,ast.Constant) and e.value is True:
        return None,"all"
    if call(e,"Eq") and len(e.args)==2 and name(e.args[0],"x"):
        return number(e.args[1]),"at"
    if isinstance(e,ast.Compare) and len(e.ops)==1:
        lhs,rhs=e.left,e.comparators[0]
        less=isinstance(e.ops[0],(ast.Lt,ast.LtE))
        more=isinstance(e.ops[0],(ast.Gt,ast.GtE))
        if not (less or more):
            raise Unsupported("comparison")
        if name(lhs,"x"):
            return number(rhs),"left" if less else "right"
        if name(rhs,"x"):
            return number(lhs),"right" if less else "left"
    raise Unsupported("nonlocal predicate")


def compile_expr(e,env,cuts):
    if name(e,"x"):
        return lambda x,rev:(Q(0),Q(1))
    if isinstance(e,ast.Name) and e.id in env:
        d=env[e.id]
        if d is None:
            raise Unsupported("unqualified assignment")
        p,c=d
        cuts.update(c)
        return p
    if call(e,"Piecewise"):
        rules=[]
        for p in e.args:
            if not isinstance(p,ast.Tuple) or len(p.elts)!=2:
                raise Unsupported("branch")
            value,guard=p.elts
            b,s=condition(guard)
            if b is not None:
                if not isinstance(b,Q):
                    raise Unsupported("nonfinite breakpoint")
                cuts.add(b)
            rules.append((b,s,compile_expr(value,env,cuts)))
        def piecewise(x,rev):
            for b,s,f in reversed(rules) if rev else rules:
                if s=="all" or s=="at" and x==b or s=="left" and x<b or s=="right" and x>b:
                    return f(x,rev)
            return None
        return piecewise
    if isinstance(e,ast.BinOp):
        f=compile_expr(e.left,env,cuts)
        if isinstance(e.op,ast.Pow):
            n=number(e.right)
            if not isinstance(n,Q) or n.denominator!=1 or n<0 or n>8:
                raise Unsupported("power")
            def exponent(x,rev):
                v=f(x,rev)
                if v is None:
                    return None
                out=(Q(1),)
                for _ in range(int(n)):
                    out=multiply(out,v)
                return out
            return exponent
        g=compile_expr(e.right,env,cuts)
        op=e.op
        if isinstance(op,ast.Mult):
            binary=multiply
        elif isinstance(op,ast.Add):
            binary=add
        elif isinstance(op,ast.Sub):
            binary=lambda a,b:add(a,tuple(-k for k in b))
        else:
            raise Unsupported("binop")
        def result(x,rev):
            a,b=f(x,rev),g(x,rev)
            return None if a is None or b is None else binary(a,b)
        return result
    k=number(e)
    if not isinstance(k,Q):
        raise Unsupported("nonfinite expression")
    return lambda x,rev:(k,)


def integral(f,cuts,a,b,rev=False):
    if a==b:
        return Q(0)
    if a>b:
        z=integral(f,cuts,b,a,rev)
        return -z if isinstance(z,Q) else z
    grid=[a]+sorted(x for x in cuts if a<x<b)+[b]
    total=Q(0)
    for l,u in zip(grid,grid[1:]):
        c=(Q(0) if l==-inf and u==inf else
           u-1 if l==-inf else l+1 if u==inf else (l+u)/2)
        p=f(c,rev)
        if p is None:
            return UNDEFINED
        if l==-inf or u==inf:
            if any(p):
                return "nonzero polynomial on unbounded tail"
        else:
            total+=sum(k*(u**n-l**n)/n for n,k in enumerate(p,1))
    return total


def audit(path):
    raw=path.read_bytes()
    assert hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==BLOB
    rows=[]
    skipped=0
    for code in ast.parse(raw).body:
        if not isinstance(code,ast.FunctionDef) or code.name not in TARGETS:
            continue
        env={}
        for st in code.body:
            if isinstance(st,ast.Assign) and len(st.targets)==1 and isinstance(st.targets[0],ast.Name):
                cuts=set()
                try: new=(compile_expr(st.value,env,cuts),cuts)
                except Unsupported: new=None
                env[st.targets[0].id]=new
            if not (isinstance(st,ast.Assert) and isinstance(st.test,ast.Compare)):
                continue
            cx=st.test
            if len(cx.ops)!=1 or not isinstance(cx.ops[0],ast.Eq) or not call(cx.left,"integrate"):
                continue
            if len(cx.left.args)!=2:
                continue
            expr,limits=cx.left.args
            if not (isinstance(limits,ast.Tuple) and len(limits.elts)==3 and name(limits.elts[0],"x")):
                continue
            try:
                cuts=set()
                fn=compile_expr(expr,env,cuts)
                a,b=map(number,limits.elts[1:])
                ref=UNDEFINED if name(cx.comparators[0],"Undefined") else number(cx.comparators[0])
            except Unsupported:
                skipped+=1
                continue
            z=integral(fn,cuts,a,b)
            reverse=integral(fn,cuts,a,b,True)
            rows.append(dict(line=st.lineno,source_group=code.name,
                             verified=z==ref,reverse_order_matches=reverse==ref,
                             uncovered=z==UNDEFINED,orientation_reversed=a>b))
    assert len(rows)>=9 and any(x["uncovered"] for x in rows)
    return dict(git_blob=BLOB,qualified=len(rows),verified=sum(x["verified"] for x in rows),
                reverse_order_matches=sum(x["reverse_order_matches"] for x in rows),
                source_groups=len(set(x["source_group"] for x in rows)),skipped=skipped,rows=rows,fit_admitted=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True)
    a=p.parse_args()
    assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")

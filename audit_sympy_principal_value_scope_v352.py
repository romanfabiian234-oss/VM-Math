"""Small exact partial-fraction panel against a pinned SymPy test file."""
import argparse
import ast
import hashlib
import json
from fractions import Fraction as Q
from pathlib import Path
from audit_sympy_piecewise_scope_v351 import add, multiply

BLOB="41e1ef3aa36334189f14cf734ac2ad26d001b506"
LINEAR_FACTORS={-1:(Q(1),Q(1)),0:(Q(0),Q(1)),1:(Q(-1),Q(1))}
QUAD=(Q(1),Q(0),Q(1))


def scale(a,k):
    return tuple(k*x for x in a)


def prod(items):
    out=(Q(1),)
    for x in items:
        out=multiply(out,x)
    return out


def normalized(poly):
    return tuple((i,k) for i,k in enumerate(poly) if k)


# Each row lists numerator, whether quad in denominator, simple pole residues, constant, quad residue.
CASES={
    "g":((1,),False,{0:Q(1)},0,Q(0),"1 / x"),
    "d":((1,),False,{-1:Q(-1,2),1:Q(1,2)},0,Q(0),"1 / (x ** 2 - 1)"),
    "v":((0,1),False,{-1:Q(1,2),1:Q(1,2)},0,Q(0),"x / (x ** 2 - 1)"),
    "s":((0,0,1),False,{-1:Q(-1,2),1:Q(1,2)},1,Q(0),"x ** 2 / (x ** 2 - 1)"),
    "f":((1,),True,{-1:Q(-1,4),1:Q(1,4)},0,Q(-1,2),"1 / ((x ** 2 - 1) * (1 + x ** 2))"),
}


def certificate(k,whole):
    N,quad,res,c,d,_=CASES[k]
    tail=[QUAD] if quad else []
    denominator=prod(list(LINEAR_FACTORS[i] for i in res)+tail)
    reconstructed=scale(denominator,c)
    for p,r in res.items():
        reconstructed=add(reconstructed,scale(prod([LINEAR_FACTORS[i] for i in res if i!=p]+tail),r))
    if quad:
        reconstructed=add(reconstructed,scale(prod([LINEAR_FACTORS[i] for i in res]),d))
    assert normalized(N)==normalized(reconstructed)
    assert all(-2<p<2 and r for p,r in res.items())
    if whole:
        # Equal tail cutoffs: each log difference tends to 0. Interior
        # paired exclusions also tend to 0 after the displayed pole removal.
        return "oo" if c else (Q(0),Q(0),Q(0),d)
    assert 0 not in res
    return (Q(4*c),res[-1]-res[1],2*d,Q(0))


def expected(e):
    if isinstance(e,ast.Constant) and type(e.value) is int:
        return Q(e.value),Q(0),Q(0),Q(0)
    if isinstance(e,ast.Name):
        if e.id=="pi":
            return Q(0),Q(0),Q(0),Q(1)
        if e.id=="oo":
            return "oo"
    if isinstance(e,ast.Call) and isinstance(e.func,ast.Name) and len(e.args)==1:
        name,num=e.func.id,e.args[0]
        if isinstance(num,ast.Constant):
            if (name,num.value)==("log",3):return Q(0),Q(1),Q(0),Q(0)
            if (name,num.value)==("atan",2):return Q(0),Q(0),Q(1),Q(0)
    if isinstance(e,ast.UnaryOp) and isinstance(e.op,ast.USub):
        return scale(expected(e.operand),-1)
    if isinstance(e,ast.BinOp):
        a,b=expected(e.left),expected(e.right)
        if isinstance(e.op,ast.Add):return add(a,b)
        if isinstance(e.op,ast.Sub):return add(a,scale(b,-1))
        if isinstance(e.op,ast.Div) and not any(b[1:]) and b[0]:return scale(a,1/b[0])
    raise ValueError("expected form outside panel")


def audit(path):
    raw=path.read_bytes()
    assert hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==BLOB
    node=next(f for f in ast.parse(raw).body if isinstance(f,ast.FunctionDef) and f.name=="test_principal_value")
    assignments={}
    rows=[]
    for st in node.body:
        if isinstance(st,ast.Assign) and len(st.targets)==1 and isinstance(st.targets[0],ast.Name):
            assignments[st.targets[0].id]=ast.dump(st.value)
        if not isinstance(st,ast.Assert) or not isinstance(st.test,ast.Compare):
            continue
        c=st.test
        lhs=c.left
        if not (isinstance(lhs,ast.Call) and isinstance(lhs.func,ast.Attribute) and lhs.func.attr=="principal_value"):
            continue
        call=lhs.func.value
        assert isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id=="Integral"
        k,t=call.args
        if not isinstance(k,ast.Name) or k.id not in CASES or not isinstance(t,ast.Tuple):
            continue
        target,a,b=t.elts
        if not isinstance(target,ast.Name) or target.id!="x":
            continue
        aa,bb=ast.unparse(a),ast.unparse(b)
        if (aa,bb) not in (("-oo","oo"),("-2","2")):
            continue
        assert assignments[k.id]==ast.dump(ast.parse(CASES[k.id][-1],mode="eval").body)
        assert len(c.ops)==1 and isinstance(c.ops[0],(ast.Eq,ast.Is))
        gold=expected(c.comparators[0])
        got=certificate(k.id,aa=="-oo")
        rows.append(dict(line=st.lineno,root=k.id,whole_real=aa=="-oo",exact=got==gold,
                         scoped_pv_finite=got!="oo",ordinary_converges=False))
    assert len(rows)==9 and all(r["exact"] for r in rows)
    return dict(git_blob=BLOB,qualified=len(rows),verified=sum(r["exact"] for r in rows),
                finite_pv_ordinary_diverges=sum(r["scoped_pv_finite"] for r in rows),
                distinct_integrands=len(set(r["root"] for r in rows)),cases=rows,fit_admitted=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True)
    a=p.parse_args()
    assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")

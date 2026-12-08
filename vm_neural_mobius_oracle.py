"""Offline exact scope and answer oracle for sealed affine-over-affine equations."""
import argparse
import ast
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import re


LEX=re.compile(r"[0-9]+|x|[+*/()=\-]|[ \t\r\n]+")
OPS={ast.Add:lambda a,b:a+b,ast.Sub:lambda a,b:a-b,ast.Mult:lambda a,b:a*b,ast.Div:lambda a,b:a/b}
ONE=(Q(1),)
X=(Q(0),Q(1))


def clean(a):
    a=list(a)
    while len(a)>1 and not a[-1]:a.pop()
    return tuple(a)


def plus(a,b,sign=1):
    return clean((a[i] if i<len(a) else 0)+sign*(b[i] if i<len(b) else 0)
                 for i in range(max(len(a),len(b))))


def times(a,b):
    z=[Q(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):z[i+j]+=x*y
    return clean(z)


def parse(equation):
    if not isinstance(equation,str) or not equation.isascii() or len(equation)>660 or equation.count("=")!=1:
        raise ValueError("equation_bound")
    trees=[];counts=[]
    for side in equation.split("="):
        words=LEX.findall(side)
        if len(side)>330 or "".join(words)!=side:
            raise ValueError("unknown_token")
        tokens=[]; depth=0; want=True
        for t in words:
            if t.isspace():continue
            if t.isdigit():
                if not want or len(t)>2 or not 0<=int(t)<=30 or str(int(t))!=t:
                    raise ValueError("bad_literal_or_adjacency")
                want=False
            elif t=="x":
                if not want:raise ValueError("adjacent_variable")
                want=False
            elif t=="(":
                if not want:raise ValueError("implicit_multiplication")
                depth+=1
                if depth>18:raise ValueError("nesting_bound")
            elif t==")":
                if want or depth<=0:raise ValueError("unmatched_close")
                depth-=1
            else:
                if want or t=="=":raise ValueError("binary_operator_expected")
                want=True
            tokens.append(t)
        if depth or want or not 1<=len(tokens)<=110:
            raise ValueError("incomplete_or_token_bound")
        # The lexical state machine forbids Python-specific alternate literals
        # and adjacent operator forms; AST is only for precedence and nesting.
        try:trees.append(ast.parse("".join(tokens),mode="eval").body)
        except (SyntaxError,RecursionError) as e:raise ValueError("malformed_syntax") from e
        counts.append(tokens.count("x"))
    return trees,counts


def form(t,holes):
    """Retain denominator zeros of the original tree even when they cancel."""
    if isinstance(t,ast.Name):return X,ONE
    if isinstance(t,ast.Constant):return (Q(t.value),),ONE
    a,b=form(t.left,holes)
    c,d=form(t.right,holes)
    op=type(t.op)
    if op==ast.Add:return plus(times(a,d),times(b,c)),times(b,d)
    if op==ast.Sub:return plus(times(a,d),times(b,c),-1),times(b,d)
    if op==ast.Mult:return times(a,c),times(b,d)
    if op!=ast.Div:raise ValueError("unsupported_ast")
    if len(c)==1:
        if not c[0]:raise ZeroDivisionError("identically_zero_denominator")
    else:
        if len(c)!=2:raise ValueError("nonlinear_denominator")
        holes.add(-c[0]/c[1])
    return times(a,d),times(b,c)


def subst(t,x):
    if isinstance(t,ast.Name):return x
    if isinstance(t,ast.Constant):return Q(t.value)
    return OPS[type(t.op)](subst(t.left,x),subst(t.right,x))


def _classify(text):
    """Classify an equation without executing a learned parser or evaluator."""
    r=dict(status=None,reason=None,answer=None,excluded=[],degree=None,roots_considered=[],
           occurrences=None,prior_one_x_shape=False)
    try:
        (l,p),counts=parse(text)
    except ValueError as e:
        r.update(status="malformed",reason=str(e));return r
    r["occurrences"]=counts
    r["prior_one_x_shape"]=sum(counts)==1
    if max(counts)>1:
        r.update(status="unsupported",reason="multiple_occurrences_on_one_side");return r
    holes=set()
    try:
        a,b=form(l,holes);c,d=form(p,holes)
    except ZeroDivisionError:
        r.update(status="undefined",reason="identically_zero_denominator",excluded=list(map(str,sorted(holes))))
        return r
    r["excluded"]=list(map(str,sorted(holes)))
    k=plus(times(a,d),times(c,b),-1)
    degree=len(k)-1
    r["degree"]=degree
    if degree>1:
        r.update(status="unsupported",reason="quadratic_equality");return r
    if degree==0:
        # Even an identity with finite holes still has infinitely many values.
        r.update(status="none" if k[0] else "infinite",
                 reason="constant_contradiction" if k[0] else "identity")
        return r
    x=-k[0]/k[1]
    r["roots_considered"]=[str(x)]
    try:
        valid=subst(l,x)==subst(p,x)
    except ZeroDivisionError:
        valid=False
    if x in holes or not valid:
        r.update(status="none",reason="extraneous_root_outside_original_domain")
    else:
        r.update(status="unique",answer=str(x))
    return r


def classify(text):
    """Return runtime-shaped status, exact Fraction answer and detailed classification."""
    r=_classify(text)
    kind=r["status"]
    return dict(r,status="unique" if kind=="unique" else "refused",classification=kind,
                answer=Q(r["answer"]) if r["answer"] is not None else None)


def audit_panel(rows):
    """Check supplied answers without modifying the panel or consulting a model."""
    if not isinstance(rows,list) or len(rows)>5000:
        raise ValueError("panel bound")
    expected=Counter();seen=set();details=[];errors=[];baseline=Counter()
    statuses={"unique","refused","none","infinite","undefined","malformed","unsupported"}
    for d in rows:
        key=d["id"]
        if not isinstance(key,str) or key in seen or "answer" not in d:
            raise ValueError("invalid or duplicate panel row")
        seen.add(key)
        equation=d.get("equation",d.get("text")); want=d["status"]
        if want not in statuses:raise ValueError("unknown expected status")
        got=_classify(equation);expected[want]+=1
        answer=d["answer"]
        if want=="unique":
            correct=got["status"]=="unique" and type(answer) in (int,str) and len(str(answer))<=100
            if correct:
                try:correct=Q(answer)==Q(got["answer"])
                except (ValueError,ArithmeticError):correct=False
        else:correct=(got["status"]==want or want=="refused" and got["status"]!="unique") and answer is None
        if "reason" in d and d["reason"] is not None:
            correct=correct and d["reason"]==got["reason"]
        if not correct:errors.append(key)
        shape="one_x_shape" if got["prior_one_x_shape"] else "outside_one_x_shape"
        baseline[shape]+=1
        baseline[f"{shape}:{got['status']}"]+=1
        details.append(dict(id=key,key_matches=correct,**got))
    return dict(ok=not errors,rows=len(rows),expected=expected,errors=errors,
                baseline_scope=baseline,details=details,
                baseline_caveat="prior one-x signature only, not measured solver coverage or accuracy")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("--expect-sha256")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    raw=a.panel.read_bytes()
    if len(raw)>4_000_000:raise ValueError("panel byte limit")
    tag=sha256(raw).hexdigest()
    if a.expect_sha256 is not None and a.expect_sha256!=tag:raise ValueError("panel seal changed")
    doc=audit_panel(json.loads(raw));doc["fixture_sha256"]=tag
    out=json.dumps(doc,indent=2,sort_keys=True,allow_nan=False)+"\n"
    if a.out:
        with a.out.open("x") as f:f.write(out)
    else:print(out,end="")


if __name__=="__main__":
    main()

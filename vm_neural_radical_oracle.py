"""Independent offline exact roots for a positive nonsquare cross-quadratic.

Radical root dictionaries encode p + q*sqrt(d); p, q and d are exact rational
strings. The oracle preserves the unreduced cross-polynomial discriminant.
Equivalent positive nonsquare radicands do not need to share its D.
"""
import argparse
import ast
from fractions import Fraction as Q
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path

from vm_neural_mobius_oracle import form,parse,plus,times


def _square(x):
    return x>=0 and isqrt(x.numerator)**2==x.numerator and isqrt(x.denominator)**2==x.denominator


def _symbol(x):
    if type(x) not in (str,int,Q) or len(str(x))>256:
        raise ValueError("expected exact bounded rational component")
    return Q(x)


def _parts(root):
    if isinstance(root,dict):
        p,q,d=(_symbol(root[k]) for k in ("p","q","d"))
    elif isinstance(root,(tuple,list)) and len(root)==3:
        p,q,d=(_symbol(z) for z in root)
    else:raise ValueError("expected p,q,d root")
    if q==0 or d<=0 or _square(d):
        raise ValueError("root must use a nonzero coefficient and positive nonsquare radicand")
    return p,q,d


def equal_radical(a,b):
    """Exact equality, allowing q*sqrt(d) vs scaled radicand without factoring."""
    try:
        p,q,d=_parts(a); r,s,e=_parts(b)
        return p==r and (q>0)==(s>0) and q*q*d==s*s*e
    except (ValueError,KeyError,TypeError,ArithmeticError):
        return False


def _add(u,v,minus=False):
    a,b=u;c,d=v
    return (a-c,b-d) if minus else (a+c,b+d)


def _mul(u,v,d):
    a,b=u;c,e=v
    return a*c+b*e*d,a*e+b*c


def _substitute(t,x,d):
    if isinstance(t,ast.Name):return x
    if isinstance(t,ast.Constant):return Q(t.value),Q(0)
    u=_substitute(t.left,x,d);v=_substitute(t.right,x,d)
    op=type(t.op)
    if op is ast.Add:return _add(u,v)
    if op is ast.Sub:return _add(u,v,True)
    if op is ast.Mult:return _mul(u,v,d)
    if op is ast.Div:
        a,b=v
        denom=a*a-b*b*d
        if not denom:raise ZeroDivisionError("root lies outside original denominator domain")
        return _mul(u,(a/denom,-b/denom),d)
    raise ValueError("unsupported AST operation")


def _root_dict(p,q,d):
    return dict(p=str(p),q=str(q),d=str(d))


def _check(trees,p,q,d):
    l,r=(_substitute(t,(p,q),d) for t in trees)
    if l!=r:raise ValueError("proposed root fails substitution")
    return dict(left=list(map(str,l)),right=list(map(str,r)))


def classify_radical(eq):
    """Return two exact roots or a documented refusal; no model or float math."""
    out=dict(status="refused",answers=[],reason=None,degree=None,coefficients=None,
             discriminant=None,excluded=[],checks=[],occurrences=None)
    try:
        trees,count=parse(eq)
    except ValueError as e:
        return dict(out,reason="malformed",syntax_reason=str(e))
    out["occurrences"]=count
    if max(count)>1:return dict(out,reason="multiple_occurrences_on_one_side")
    holes=set()
    try:
        (l,ld),(r,rd)=(form(t,holes) for t in trees)
    except ZeroDivisionError:
        return dict(out,reason="identically_zero_denominator",excluded=list(map(str,sorted(holes))))
    except ValueError as e:
        return dict(out,reason="unsupported_grammar",scope_reason=str(e))
    poly=plus(times(l,rd),times(r,ld),-1)
    degree=len(poly)-1
    out.update(degree=degree,coefficients=list(map(str,poly)),excluded=list(map(str,sorted(holes))))
    if degree!=2:return dict(out,reason="degree_out_of_scope")
    c,b,a=poly
    d=b*b-4*a*c
    out["discriminant"]=str(d)
    if d<=0:return dict(out,reason="nonpositive_discriminant")
    if _square(d):return dict(out,reason="square_discriminant")
    p=-b/(2*a);q=abs(1/(2*a))
    expected=[];checks=[]
    for k in (-q,q):
        try:
            checked=_check(trees,p,k,d)
        except ZeroDivisionError:
            return dict(out,reason="root_outside_original_domain")
        except ValueError:
            return dict(out,reason="root_fails_original_equation")
        expected.append(_root_dict(p,k,d))
        checks.append(checked)
    return dict(out,status="two",answers=expected,checks=checks)


def verify_radical(eq,proposed):
    """Check both roots as a set and substitute proposed representations exactly."""
    exact=classify_radical(eq)
    if exact["status"]!="two":
        return dict(ok=False,reason="outside_radical_scope",classification=exact)
    try:
        if not isinstance(proposed,(list,tuple)) or len(proposed)!=2:
            raise ValueError("expected exactly two root values")
        trees,_=parse(eq)
        used=set();checks=[]
        for raw in proposed:
            p,q,d=_parts(raw)
            match=next((i for i,r in enumerate(exact["answers"]) if equal_radical(raw,r)),None)
            if match is None or match in used:raise ValueError("missing, duplicate or wrong radical root")
            used.add(match)
            checks.append(_check(trees,p,q,d))
        return dict(ok=True,reason=None,checks=checks,classification=exact)
    except (ValueError,TypeError,KeyError,ArithmeticError) as e:
        return dict(ok=False,reason=str(e),classification=exact)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("--expect-sha256")
    a=p.parse_args()
    raw=a.panel.read_bytes()
    if len(raw)>4_000_000:raise ValueError("panel exceeds bound")
    digest=sha256(raw).hexdigest()
    if a.expect_sha256 and a.expect_sha256!=digest:raise ValueError("panel seal changed")
    rows=json.loads(raw)
    if not isinstance(rows,list) or len(rows)>5000:raise ValueError("invalid panel count")
    out=[]
    for row in rows:
        e=row.get("equation",row.get("text"))
        result=classify_radical(e)
        if row.get("answers") is not None and result["status"]=="two":
            result["provided_matches"]=verify_radical(e,row["answers"])["ok"]
        out.append(dict(id=row["id"],**result))
    print(json.dumps(dict(panel_sha256=digest,results=out),sort_keys=True,indent=2,allow_nan=False))


if __name__=="__main__":
    main()

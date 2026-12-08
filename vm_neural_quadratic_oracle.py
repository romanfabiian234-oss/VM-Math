"""Offline exact rational quadratic answers for the one-x-per-side language.

Pure standard-library code, never part of controller inference. The domain
comes from the original syntax tree, not a canceled/reformatted polynomial.
"""
import argparse
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path

from vm_neural_mobius_oracle import form,parse,plus,subst,times


def _sqrt(q):
    if q<0:raise ValueError("negative exact square root")
    a,b=isqrt(q.numerator),isqrt(q.denominator)
    return Q(a,b) if a*a==q.numerator and b*b==q.denominator else None


def classify_quadratic(eq):
    """Return status, exact sorted rational answer strings and scope details."""
    out=dict(status="refused",answers=[],reason=None,degree=None,coefficients=None,
             discriminant=None,excluded=[],formal_roots=[],rejected_roots=[],occurrences=None)
    try:
        (l,r),counts=parse(eq)
    except ValueError as e:
        out.update(reason="malformed",syntax_reason=str(e))
        return out
    out["occurrences"]=counts
    if max(counts)>1:
        out["reason"]="multiple_occurrences_on_one_side"
        return out
    holes=set()
    try:
        a,b=form(l,holes);c,d=form(r,holes)
    except ZeroDivisionError:
        out.update(reason="identically_zero_denominator",excluded=list(map(str,sorted(holes))))
        return out
    except ValueError:
        out["reason"]="unsupported_grammar"
        return out
    out["excluded"] = list(map(str,sorted(holes)))
    coeff=plus(times(a,d),times(c,b),-1)
    degree=len(coeff)-1
    out.update(degree=degree,coefficients=list(map(str,coeff)))
    if degree>2:
        out["reason"]="degree_out_of_scope"
        return out
    if degree==0:
        if coeff[0]:out.update(status="none",reason="constant_contradiction")
        else:out["reason"]="identity"
        return out
    if degree==1:
        b,a=coeff
        roots=[-b/a]
    else:
        c,b,a=coeff
        delta=b*b-4*a*c
        out["discriminant"]=str(delta)
        if delta<0:
            out.update(status="none",reason="negative_discriminant")
            return out
        root=_sqrt(delta)
        if root is None:
            out["reason"]="nonsquare_rational_discriminant"
            return out
        # A double root is one distinct rational candidate.
        roots=sorted({(-b-root)/(2*a),(-b+root)/(2*a)})
    out["formal_roots"]=list(map(str,roots))
    passed=[]
    for x in roots:
        # Always substitute into the original trees, including when a
        # denominator appears to cancel in the cross polynomial.
        try:
            ok=subst(l,x)==subst(r,x)
        except ZeroDivisionError:
            ok=False
        if ok and x not in holes:passed.append(str(x))
        else:out["rejected_roots"].append(str(x))
    out["answers"]=passed
    out["status"]=("none","unique","two")[len(passed)]
    if not passed:out["reason"]="extraneous_roots_outside_original_domain"
    return out


def audit_panel(rows):
    """Verify authored labels and report exact status and degree separately."""
    if not isinstance(rows,list) or len(rows)>5000:raise ValueError("panel bound")
    ids=set();details=[];errors=[];statuses=Counter();degrees=Counter()
    for row in rows:
        i=row["id"]
        if not isinstance(i,str) or i in ids:raise ValueError("bad or duplicate ID")
        ids.add(i)
        r=classify_quadratic(row.get("equation",row.get("text")))
        statuses[r["status"]]+=1;degrees[str(r["degree"])]+=1
        ref=row.get("answers",row.get("answer"))
        if ref is None:ref=[]
        if isinstance(ref,(str,int)):ref=[ref]
        good=r["status"]==row["status"] and isinstance(ref,list) and len(ref)<=2
        if good:
            try:
                good=(all(type(x) in (str,int) and len(str(x))<=100 for x in ref)
                      and sorted(map(Q,ref))==list(map(Q,r["answers"])))
            except (ValueError,ArithmeticError):
                good=False
        if row.get("reason") is not None:good=good and r["reason"]==row["reason"]
        if not good:errors.append(i)
        details.append(dict(id=i,key_matches=good,**r))
    return dict(ok=not errors,rows=len(rows),errors=errors,statuses=statuses,degrees=degrees,details=details)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("--expect-sha256")
    a=p.parse_args()
    raw=a.panel.read_bytes()
    if len(raw)>4_000_000:raise ValueError("panel byte bound")
    digest=sha256(raw).hexdigest()
    if a.expect_sha256 is not None and a.expect_sha256!=digest:raise ValueError("panel seal changed")
    r=audit_panel(json.loads(raw))
    print(json.dumps(dict(r,fixture_sha256=digest),indent=2,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()

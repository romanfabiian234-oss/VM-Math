"""Explicit named rational systems with one or several separate query expressions."""
import re
from algebra_adjoint import prepare_adjoint

IDENTIFIER=re.compile(r"[A-Za-z][A-Za-z0-9_]{0,19}")


def run(x,number):
    ids=x["variables"]
    rows=x["equations"]
    goals=x["goals"]
    if (not isinstance(ids,list) or not 1<=len(ids)<=48 or
        any(not isinstance(k,str) or not IDENTIFIER.fullmatch(k) for k in ids) or
        len(set(ids))!=len(ids) or not isinstance(rows,list) or len(rows)>80 or
        not isinstance(goals,list) or not 1<=len(goals)<=24):
        raise ValueError("bounded explicit rational system required")
    index={a:i for i,a in enumerate(ids)}
    def terms(a):
        if not isinstance(a,dict) or not set(a)<=index.keys():
            raise ValueError("all variables must be declared")
        return {index[i]:number(v) for i,v in a.items()}
    result=[]
    for a in rows:
        if not isinstance(a,dict) or set(a)!={"terms","equals"}:
            raise ValueError("invalid equation")
        result.append((terms(a["terms"]),number(a["equals"])))
    plans=tuple(terms(v) for v in goals)
    try:
        out=prepare_adjoint(len(ids),result).many(plans)
    except OverflowError:
        return {"status":"unresolved","verified":False,"reason":"exact arithmetic bound reached"}
    if all(x.status=="inconsistent" for x in out):
        return {"status":"inconsistent","verified":True}
    return {"status":"complete","verified":True,
            "answers":[{"status":"exact","value":str(x.answer)}
                        if x.status=="proved" else {"status":"underdetermined"}
                        for x in out]}

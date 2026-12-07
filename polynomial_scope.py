"""Scope-preserving bounded polynomial definitions, composition, and derivatives."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import re
import resource
import time

from expression_eval import Unsupported, execute, parse
from linear_external import sample
from linear_system_2 import solve_system
from composed_linear import checked
from polynomial_hybrid import solve as old, from_own, from_sympy
from polynomial_verified import ENVELOPES, add, horner, narrow

FN=re.compile(r"Let ([a-z])\(([a-z])\) (=|be the (?:(first|second|third|fourth|fifth) )?derivative of) (.+)")
LET=re.compile(r"Let ([a-z]) (?:be|=) (.+)")
ORD={"first":1,"second":2,"third":3,"fourth":4,"fifth":5}
BOUND=8


def bounded(p):
    while len(p)>1 and not p[-1]:p.pop()
    if len(p)>BOUND+1 or any(max(x.numerator.bit_length(),x.denominator.bit_length())>140 for x in p):
        raise Unsupported("intermediate_polynomial_bound")
    return p


def plus(a,b,sign=1):
    out=[Q(0)]*max(len(a),len(b))
    for i,x in enumerate(a):out[i]+=x
    for i,x in enumerate(b):out[i]+=sign*x
    return bounded(out)


def prod(a,b):
    p=[Q(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):p[i+j]+=x*y
    return bounded(p)


def compose(a,b):
    res=[Q(0)]
    for k in reversed(a):res=plus(prod(res,b),[k])
    return res


def diff(a,n):
    for _ in range(n):a=[i*v for i,v in enumerate(a) if i] or [Q(0)]
    return a


def code(expression,params,scalars,funcs):
    p=parse(expression,variable=params,bindings=scalars,functions=funcs)
    return [(k,v) if k!="variable" or v not in scalars else ("number",str(scalars[v])) for k,v in p]


def polynomial(p,funcs):
    st=[]
    for k,v in p:
        if k=="number":r=[Q(v)]
        elif k=="variable":r=[Q(0),Q(1)]
        elif k=="call":r=compose(funcs[v],st.pop())
        elif k=="unary":
            r=st.pop()
            if v=="-":r=[-x for x in r]
        else:
            b,a=st.pop(),st.pop()
            if v in "+-":r=plus(a,b,1 if v=="+" else -1)
            elif v=="*":r=prod(a,b)
            elif v=="/" and len(b)==1 and b[0]:r=[x/b[0] for x in a]
            elif v=="**" and len(b)==1 and b[0].denominator==1 and 0<=b[0]<=BOUND:
                r=[Q(1)]
                for _ in range(int(b[0])):r=prod(r,a)
            else:raise Unsupported("not_polynomial")
        st.append(bounded(r))
    return st[0]


def compile_scope(text,assumptions=0):
    if not isinstance(text,str) or len(text)>384 or "\n" in text:
        raise Unsupported("length")
    parts=text.split(". ")
    if len(parts)>8:
        raise Unsupported("premise_bound")
    if len(parts)>1 and re.fullmatch(r"(?:What is|Calculate) [a-z][?.]",parts[-1]):
        parts[-2:]=[". ".join(parts[-2:])]
    scalars,funcs={},{}
    for premise in parts[:-1]:
        m=FN.fullmatch(premise)
        if m:
            name,arg,mode,ordinal,expr=m.groups()
            if name in funcs or name in scalars or arg in funcs or arg in scalars or name==arg:
                raise Unsupported("scope_collision")
            f=polynomial(code(expr,arg,scalars,funcs),funcs)
            funcs[name]=f if mode=="=" else diff(f,ORD.get(ordinal,1))
            continue
        if assumptions and premise.startswith("Suppose "):
            body=premise[len("Suppose "):]
            if "," in body:
                if assumptions<2:
                    raise Unsupported("system_disabled")
                solution=solve_system(body,scalars,None)
                if set(solution)&funcs.keys():
                    raise Unsupported("scope_collision")
                scalars.update(solution)
                continue
            if body.count("=")!=1:
                raise Unsupported("premise_format")
            lhs,rhs=body.split("=")
            fresh=set(re.findall(r"\b[a-z]\b",body))-scalars.keys()
            if len(fresh)!=1 or fresh&funcs.keys():
                raise Unsupported("premise_not_unique_symbol")
            name=next(iter(fresh))
            value=checked(code(lhs,name,scalars,{}),code(rhs,name,scalars,{}))
            scalars[name]=value
            continue
        m=LET.fullmatch(premise)
        if not m:
            raise Unsupported("unknown_premise")
        name,expr=m.groups()
        if name in funcs or name in scalars:
            raise Unsupported("scope_collision")
        val=polynomial(code(expr,None,scalars,funcs),funcs)
        if len(val)!=1:
            raise Unsupported("non_scalar_binding")
        scalars[name]=val[0]
    final=parts[-1]
    if final.startswith("Factor ") and final.endswith("."):
        expr=final[7:-1]
        free=set(re.findall("[A-Za-z]",expr))-scalars.keys()-funcs.keys()
        if len(free)!=1:raise Unsupported("free_variable")
        v=next(iter(free))
        return narrow(polynomial(code(expr,v,scalars,funcs),funcs)),v,funcs,None,None
    if not final.endswith((".", "?")):
        raise Unsupported("last_terminator")
    for form in ENVELOPES:
        m=form.fullmatch(final[:-1])
        if not m:continue
        expr=m["eq"]
        free=set(re.findall("[A-Za-z]",expr))-scalars.keys()-funcs.keys()
        hint=m.groupdict().get("var")
        if len(free)!=1 or (hint is not None and hint not in free) or expr.count("=")!=1:
            continue
        a,b=expr.split("=")
        v=next(iter(free))
        aa,bb=code(a,v,scalars,funcs),code(b,v,scalars,funcs)
        return add(polynomial(aa,funcs),polynomial(bb,funcs),-1),None,funcs,aa,bb
    raise Unsupported("goal_envelope")


def solve(q,assumptions=0):
    p,v,funcs,l,r=compile_scope(q,assumptions)
    try:
        scale,cert=from_own(p)
    except Unsupported as e:
        if str(e)!="factor_search_budget":raise
        scale,cert=from_sympy(p)
    if l is not None:
        def call(name,value):return horner(funcs[name],value)
        for x,_ in cert:
            if execute(l,Q,substitute=x,apply=call)!=execute(r,Q,substitute=x,apply=call):
                raise RuntimeError("substitution conflict")
    return scale,cert,v,p


def run():
    start=time.process_time()
    panels={}
    for seed,n in ((37413,160),(46301,160)):
        rows,source=sample(seed,n,"polynomial_roots_composed")
        metrics={}
        for method in ("old","scoped"):
            cs=Counter(total=n)
            wall=time.perf_counter()
            for q,g in rows:
                try:
                    if method=="old":
                        scale,cert,v,_,p=old(q,True)
                    else:
                        scale,cert,v,p=solve(q)
                    if v is not None:
                        gold_var=set(re.findall("[A-Za-z]",g))
                        if len(gold_var)!=1:raise Unsupported("reference_format")
                        reference=narrow(polynomial(code(g,next(iter(gold_var)),{},{}),{}))
                        right=p==reference
                    else:
                        right=[x for x,_ in cert]==sorted({Q(x.strip()) for x in g.split(",")})
                    cs["right" if right else "wrong"]+=1
                except (Unsupported,ArithmeticError,ValueError) as e:
                    cs["refused"]+=1
                    cs["reason_"+(str(e) if isinstance(e,Unsupported) else type(e).__name__)]+=1
            metrics[method]={"counts":cs,"wall_s":time.perf_counter()-wall}
        panels[seed]={"source":source,"metrics":metrics}
    return {"panels":panels,"cpu_s":time.process_time()-start,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(),indent=2,sort_keys=True)+"\n")

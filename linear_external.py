"""Verified exact linear-equation solver, evaluated against a pinned external generator."""
import argparse
import hashlib
import json
import random
import re
import resource
import time
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path

from expression_eval import REVERSE, Unsupported, execute, parse

QUESTION=re.compile(r"Solve ([^=]{1,180}) = ([^=]{1,180}) for ([a-z])\.",re.ASCII)


def compile_question(question):
    m=QUESTION.fullmatch(question)
    if not m:
        raise Unsupported("unsupported_envelope")
    lhs,rhs,var=m.groups()
    return parse(lhs,variable=var),parse(rhs,variable=var),var


def affine(program):
    """Return (coefficient, constant), rejecting every nonlinear step."""
    stack=[]
    for kind,value in program:
        if kind=="number":
            a,b=Q(0),Q(value)
        elif kind=="variable":
            a,b=Q(1),Q(0)
        elif kind=="unary":
            a,b=stack.pop()
            if value=="-":
                a,b=-a,-b
        else:
            (c,d),(a,b)=stack.pop(),stack.pop()
            if value=="+":
                a,b=a+c,b+d
            elif value=="-":
                a,b=a-c,b-d
            elif value=="*" and not (a and c):
                a,b=a*d+b*c,b*d
            elif value=="/" and not c and d:
                a,b=a/d,b/d
            elif value=="**" and not (a or c) and d.denominator==1 and -20<=d<=20:
                a,b=Q(0),b**int(d)
            else:
                raise Unsupported("non_affine_or_undefined")
        if max(a.numerator.bit_length(),a.denominator.bit_length(),b.numerator.bit_length(),b.denominator.bit_length())>3072:
            raise Unsupported("number_bound")
        stack.append((a,b))
    return stack[0]


def candidate(lhs,rhs):
    a,b=affine(lhs)
    c,d=affine(rhs)
    if a==c:
        raise Unsupported("not_unique" if b==d else "inconsistent")
    return (d-b)/(a-c)


def sympy_candidate(lhs,rhs,var):
    import sympy as sy
    # Use the same bounded domain; construct expressions from values, never sympify raw text.
    affine(lhs); affine(rhs)
    symbol=sy.Symbol(var)
    def compile_ir(tokens):
        stack=[]
        for k,v in tokens:
            if k=="number":
                q=Q(v)
                x=sy.Rational(q.numerator,q.denominator)
            elif k=="variable":
                x=symbol
            elif k=="unary":
                x=stack.pop()
                if v=="-":
                    x=-x
            else:
                b,a=stack.pop(),stack.pop()
                x=REVERSE[v](a,b)
            stack.append(x)
        return stack[0]
    roots=list(sy.linsolve([compile_ir(lhs)-compile_ir(rhs)],symbol))
    if len(roots)!=1 or roots[0][0].is_Rational is not True:
        raise Unsupported("not_unique_or_inconsistent")
    x=roots[0][0]
    return Q(int(x.p),int(x.q))


def solve(question, method="rational"):
    a,b,v=compile_question(question)
    if method not in ("rational","sympy"):
        raise ValueError(method)
    result=candidate(a,b) if method=="rational" else sympy_candidate(a,b,v)
    if execute(a,Q,substitute=result)!=execute(b,Q,substitute=result):
        raise RuntimeError("candidate failed substitution")
    return result


def sample(seed, n, module_name):
    import numpy as np
    import sympy
    from mathematics_dataset import generate_settings
    from mathematics_dataset.modules import modules
    random.seed(seed)
    np.random.seed(seed)
    maker=modules.test()["algebra"][module_name]
    rows=[]
    dropped=0
    for _ in range(6*n):
        if len(rows)==n:
            break
        item=maker()
        q,g=str(item.question),str(item.answer)
        if len(q)<=generate_settings.MAX_QUESTION_LENGTH and len(g)<=generate_settings.MAX_ANSWER_LENGTH:
            rows.append((q,g))
        else:
            dropped+=1
    if len(rows)!=n:
        raise RuntimeError("not enough bounded official samples")
    stable=json.dumps(rows,ensure_ascii=True,separators=(",",":")).encode()
    return rows,{"seed":seed,"dropped":dropped,"sha256":hashlib.sha256(stable).hexdigest(),"sympy_version":sympy.__version__,"numpy_version":np.__version__}


def benchmark(rows,method):
    c=Counter()
    start=time.process_time()
    for q,g in rows:
        c["total"]+=1
        try:
            solved=solve(q,method)
            c["correct" if solved==Q(g) else "wrong"]+=1
        except (Unsupported,ArithmeticError) as e:
            c["declined"]+=1
            c["decline_"+(str(e) if isinstance(e,Unsupported) else type(e).__name__)]+=1
    return {"counts":dict(c),"cpu_s":time.process_time()-start}


def boundary():
    rows=[("Solve x+x = 2*x for x.","not_unique"),
          ("Solve x = x+1 for x.","inconsistent"),
          ("Solve x*x = 4 for x.","non_affine_or_undefined"),
          ("Solve 1/x = 4 for x.","non_affine_or_undefined"),
          ("Solve x/0 = 1 for x.","non_affine_or_undefined"),
          ("Solve 2*y = 3 for x.","unsupported_characters"),
          ("Find the angle x.","unsupported_envelope")]
    results=Counter()
    for q,g in rows:
        try:
            solve(q)
            results["false_accept"]+=1
        except Unsupported as e:
            results["expected_refusal" if str(e)==g else "other_refusal"]+=1
    return dict(results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    t=time.process_time()
    payload={}
    for name,seed,n in (("linear_1d",91273,240),("linear_1d_composed",36241,120)):
        rows,meta=sample(seed,n,name)
        payload[name]=meta|{m:benchmark(rows,m) for m in ("rational","sympy")}
    args.out.write_text(json.dumps({"experiment":payload,"boundary":boundary(),"cpu_s":time.process_time()-t,
                         "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},indent=2)+"\n")


if __name__=="__main__":
    main()

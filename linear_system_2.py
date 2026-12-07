"""Exact, bounded 2×2 premise systems with a substitution certificate."""
import argparse
import json
import re
import resource
import time
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path

from composed_linear import SINGLE, compile_premises
from expression_eval import Unsupported, execute, parse
from linear_external import sample


def vector(poly, names):
    stack=[]
    zero=(Q(0),Q(0))
    for kind,text in poly:
        if kind=="number":
            x=(*zero,Q(text))
        elif kind=="variable":
            x=(Q(text==names[0]),Q(text==names[1]),Q(0))
        elif kind=="unary":
            v=stack.pop()
            x=tuple(-a for a in v) if text=="-" else v
        else:
            b,a=stack.pop(),stack.pop()
            if text=="+":
                x=tuple(v+w for v,w in zip(a,b))
            elif text=="-":
                x=tuple(v-w for v,w in zip(a,b))
            elif text=="*" and (a[:2]==zero or b[:2]==zero):
                x=tuple(u*a[2] for u in b) if a[:2]==zero else tuple(u*b[2] for u in a)
            elif text=="/" and b[:2]==zero and b[2]:
                x=tuple(u/b[2] for u in a)
            elif text=="**" and a[:2]==zero and b[:2]==zero and b[2].denominator==1 and -20<=b[2]<=20:
                x=(*zero,a[2]**int(b[2]))
            else:
                raise Unsupported("system_non_affine")
        if max(max(y.numerator.bit_length(),y.denominator.bit_length()) for y in x)>3072:
            raise Unsupported("number_bound")
        stack.append(x)
    return stack[0]


def substitute(poly, values):
    return [("number",str(values[v])) if k=="variable" and v in values else (k,v) for k,v in poly]


def determinant(a,b,c,d):
    return a*d-b*c


def solve_system(text, known, target):
    if len(text)>358:
        raise Unsupported("system_bound")
    parts=text.split(",")
    if len(parts)!=2 or any(p.count("=")!=1 for p in parts):
        raise Unsupported("system_format")
    names=tuple(sorted(set(SINGLE.findall(text))-known.keys()))
    if len(names)!=2 or target in names:
        raise Unsupported("system_variables")
    parsed=tuple(tuple(substitute(parse(s,bindings=(*known,*names)),known) for s in part.split("=")) for part in parts)
    A,B=[],[]
    for l,r in parsed:
        x,y,z=(v-w for v,w in zip(vector(l,names),vector(r,names)))
        A.append((x,y))
        B.append(-z)
    (a,b),(c,d)=A
    det=determinant(a,b,c,d)
    if det==0:
        raise Unsupported("system_no_unique_solution")
    x,y=determinant(B[0],b,B[1],d)/det,determinant(a,B[0],c,B[1])/det
    if max(max(v.numerator.bit_length(),v.denominator.bit_length()) for v in (x,y))>3072:
        raise Unsupported("number_bound")
    result=dict(zip(names,(x,y)))
    for l,r in parsed:
        if execute(substitute(l,result),Q)!=execute(substitute(r,result),Q):
            raise RuntimeError("system failed substitution")
    return result


def benchmark(rows, method):
    c=Counter(total=len(rows))
    started=time.process_time()
    for q,g in rows:
        try:
            value,_=compile_premises(q,system_solver=solve_system if method=="2x2" else None)
            c["correct" if value==Q(g) else "wrong"]+=1
        except (Unsupported,ArithmeticError) as e:
            c["refused"]+=1
            c["why_"+(str(e) if isinstance(e,Unsupported) else type(e).__name__)]+=1
    return {"counts":dict(c),"cpu_s":time.process_time()-started}


def pure_eval(rows):
    c=Counter(total=len(rows))
    start=time.process_time()
    for q,g in rows:
        match=re.fullmatch(r"Solve (.+) for ([a-z])\.",q)
        try:
            if not match:
                raise Unsupported("system_format")
            result=solve_system(match[1],{},None)
            c["correct" if result.get(match[2])==Q(g) else "wrong"]+=1
        except (Unsupported,ArithmeticError) as e:
            c["refused"]+=1
            c["why_"+(str(e) if isinstance(e,Unsupported) else type(e).__name__)]+=1
    return {"counts":dict(c),"cpu_s":time.process_time()-start}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    args=cli.parse_args()
    t=time.process_time()
    pure,meta=sample(41921,180,"linear_2d")
    doc={"linear_2d":{"source":meta,"solve":pure_eval(pure)},"composed":{}}
    for s in (81929,16487):
        rows,m=sample(s,160,"linear_1d_composed")
        doc["composed"][str(s)]={"source":m,"base":benchmark(rows,"base"),"2x2":benchmark(rows,"2x2")}
    doc.update(cpu_s=time.process_time()-t,rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    args.out.write_text(json.dumps(doc,indent=2)+"\n")


if __name__=="__main__":
    main()

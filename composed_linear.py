"""Bounded scalar premise compiler for the DeepMind composed linear module."""
import argparse
import json
import re
import resource
import time
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path

from expression_eval import Unsupported, execute, parse
from linear_external import QUESTION, candidate, sample, solve

LET=re.compile(r"Let ([a-z]) (?:be|=) (.+)")
ASSUME=re.compile(r"Suppose ([^=,]+) = ([^=,]+)")
SINGLE=re.compile(r"\b[a-z]\b")


def bind(source, known, free=None):
    p=parse(source,variable=free,bindings=known)
    return [(k,v) if k!="variable" or v not in known else ("number",str(known[v])) for k,v in p]


def checked(lhs,rhs):
    got=candidate(lhs,rhs)
    if execute(lhs,Q,substitute=got)!=execute(rhs,Q,substitute=got):
        raise RuntimeError("substitution conflict")
    return got


def compile_premises(text, mode="scalar_assumptions", *, system_solver=None, function_scope=None):
    if len(text)>384 or "\n" in text:
        raise Unsupported("length")
    if mode not in ("let_only","scalar_assumptions"):
        raise ValueError(mode)
    parts=text.split(". ")
    if len(parts)>8:
        raise Unsupported("premise_bound")
    m=QUESTION.fullmatch(parts[-1])
    if not m:
        raise Unsupported("unsupported_envelope")
    lhs,rhs,target=m.groups()
    known={}
    evidence=[]
    for i,part in enumerate(parts[:-1]):
        let=LET.fullmatch(part)
        assume=ASSUME.fullmatch(part)
        try:
            if function_scope is not None:
                function=function_scope.declare(part,known,target)
                if function is not None:
                    name,arg=function
                    evidence.append({"step":i+1,"function":name,"argument":arg})
                    continue
            if let:
                key,expr=let.groups()
                if key==target or key in known or (function_scope is not None and key in function_scope.names):
                    raise Unsupported("redefined_symbol")
                v=(execute(bind(expr,known),Q) if function_scope is None
                   else function_scope.evaluate(expr,known))
            elif assume and mode=="scalar_assumptions":
                l,r=assume.groups()
                fresh=set(SINGLE.findall(l+" "+r))-known.keys()
                if len(fresh)!=1:
                    raise Unsupported("premise_not_one_new_symbol")
                key=fresh.pop()
                if key==target or (function_scope is not None and key in function_scope.names):
                    raise Unsupported("premise_binds_target")
                v=checked(bind(l,known,key),bind(r,known,key))
            elif part.startswith("Suppose ") and "," in part and system_solver is not None:
                solved=system_solver(part[len("Suppose "):],known,target)
                if function_scope is not None and solved.keys() & function_scope.names:
                    raise Unsupported("redefined_symbol")
                for name,amount in solved.items():
                    known[name]=amount
                    evidence.append({"step":i+1,"symbol":name,"value":str(amount)})
                continue
            elif part.startswith("Let "):
                raise Unsupported("unsupported_let")
            elif part.startswith("Suppose "):
                raise Unsupported("unsupported_suppose")
            else:
                raise Unsupported("unknown_premise")
        except ArithmeticError as err:
            raise Unsupported("undefined_premise") from err
        known[key]=v
        evidence.append({"step":i+1,"symbol":key,"value":str(v)})
    a,b=bind(lhs,known,target),bind(rhs,known,target)
    return checked(a,b),evidence


def benchmark(rows,mode):
    start=time.process_time()
    c=Counter(total=len(rows))
    for q,g in rows:
        try:
            if mode=="strict":
                pred=solve(q)
            elif mode=="drop_prefix":
                pred=solve(q.split(". ")[-1])
            else:
                pred,_=compile_premises(q,mode)
            c["correct" if pred==Q(g) else "wrong"]+=1
        except (Unsupported,ArithmeticError) as e:
            c["refused"]+=1
            c["why_"+(str(e) if isinstance(e,Unsupported) else type(e).__name__)]+=1
    return {"counts":dict(c),"cpu_s":time.process_time()-start}


def audit():
    cases=[
        ("Let a = 5. Solve 2*x+a = 9 for x.",2),
        ("Let a be 1/3. Let b be a/2. Solve x + b = 1 for x.",Q(5,6)),
        ("Let a = 3. Suppose 4*v = a+5. Solve v*x = 7 for x.",Q(7,2)),
        ("Let a = 2. Solve a+1 = x for x.",3),
        ("Let a = 8. Solve a+1 = x for x.",9),
        ("Let a = 2. Let a = 8. Solve a+1 = x for x.",None),
        ("Let a = b. Let b = 3. Solve a+1 = x for x.",None),
        ("Let a = 2. Ignore that. Solve a+1 = x for x.",None),
        ("Suppose a*b = 2. Solve 2*x = 4 for x.",None),
        ("Suppose x = 5. Solve 2*x = 4 for x.",None),
        ("Let a = 1/0. Solve 2*x = 4 for x.",None),
        ("Let a = 2. Let x = a. Solve 2*x = 4 for x.",None),
        ("Let a = 8. Solve x = x+a for x.",None),
        ("Let a(t) = 2*t. Let a = a(3). Solve x = a for x.",None),
    ]
    c=Counter()
    for q,g in cases:
        try:
            got,_=compile_premises(q)
        except (Unsupported,ArithmeticError):
            got=None
        c["match" if got==g else "mismatch"]+=1
    return dict(c)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    t=time.process_time()
    docs={}
    for seed in (53197,62843):
        rows,meta=sample(seed,160,"linear_1d_composed")
        docs[str(seed)]={"source":meta,"methods":{k:benchmark(rows,k) for k in ("strict","drop_prefix","let_only","scalar_assumptions")}}
    args.out.write_text(json.dumps({"module":"linear_1d_composed","runs":docs,"manual_audit":audit(),
      "cpu_s":time.process_time()-t,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},indent=2)+"\n")


if __name__=="__main__":
    main()

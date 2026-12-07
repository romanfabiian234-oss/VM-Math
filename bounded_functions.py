"""One-argument lexical closures in scalar premises; no Python evaluation."""
import argparse
import json
import re
import resource
import time
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q
from pathlib import Path

from composed_linear import compile_premises
from expression_eval import Unsupported, execute, parse
from linear_external import sample
from linear_system_2 import solve_system

FUNCTION=re.compile(r"Let ([a-z])\(([a-z])\) = (.+)")


@dataclass(frozen=True)
class Closure:
    body: tuple
    calls: dict


class Scope:
    def __init__(self):
        self.funcs={}

    @property
    def names(self):
        return set(self.funcs)

    def declare(self,text,known,target):
        m=FUNCTION.fullmatch(text)
        if not m:
            return None
        name,arg,expr=m.groups()
        if (name in known or name in self.funcs or name in (arg,target)
                or arg in known or arg in self.funcs):
            raise Unsupported("function_name_collision")
        p=parse(expr,variable=arg,bindings=known,functions=self.funcs)
        p=tuple(("number",str(known[v])) if k=="variable" and v in known else (k,v) for k,v in p)
        self.funcs[name]=Closure(p,dict(self.funcs))
        return name,arg

    def evaluate(self,expr,known):
        p=parse(expr,bindings=known,functions=self.funcs)
        p=[("number",str(known[v])) if k=="variable" and v in known else (k,v) for k,v in p]
        budget=32
        def run(code,closures,depth=0,argument=None):
            def call(name,value):
                nonlocal budget
                budget-=1
                if budget<0 or depth>=6:
                    raise Unsupported("function_budget")
                if name not in closures:
                    raise Unsupported("unbound_function")
                closure=closures[name]
                return run(closure.body,closure.calls,depth+1,value)
            return execute(code,Q,substitute=argument,apply=call)
        return run(p,self.funcs)


def solve(text,with_functions):
    return compile_premises(text,system_solver=solve_system,function_scope=Scope() if with_functions else None)


def benchmark(rows,method):
    start=time.process_time()
    counts=Counter(total=len(rows))
    for q,g in rows:
        try:
            prediction,_=solve(q,method)
            counts["correct" if prediction==Q(g) else "wrong"]+=1
        except (Unsupported,ArithmeticError) as e:
            counts["refused"]+=1
            counts["why_"+(str(e) if isinstance(e,Unsupported) else type(e).__name__)]+=1
    return {"counts":dict(counts),"cpu_s":time.process_time()-start}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    t=time.process_time()
    runs={}
    for seed in (33461,72617):
        rows,meta=sample(seed,160,"linear_1d_composed")
        runs[str(seed)]={"source":meta,"base":benchmark(rows,False),"functions":benchmark(rows,True)}
    data={"runs":runs,"cpu_s":time.process_time()-t,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
    args.out.write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    main()

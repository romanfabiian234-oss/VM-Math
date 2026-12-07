"""Exact normalized quantities with explicit result units; no unrestricted text claims."""
import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q
import json
from pathlib import Path
import random
import re
import resource
import time

from expression_eval import Unsupported

# Coordinates: currency, duration, distance, count. Base scales are arbitrary but fixed.
U={
 "dollar":((1,0,0,0),Q(1)), "cent":((1,0,0,0),Q(1,100)),
 "second":((0,1,0,0),Q(1)), "minute":((0,1,0,0),Q(60)), "hour":((0,1,0,0),Q(3600)),
 "foot":((0,0,1,0),Q(1)), "mile":((0,0,1,0),Q(5280)),
 "item":((0,0,0,1),Q(1)), "dozen":((0,0,0,1),Q(12)),
 "percent":((0,0,0,0),Q(1,100)), "ratio":((0,0,0,0),Q(1)),
}
CLAUSE=re.compile(r"([a-z])=([+-]?\d{1,8}(?:/\d{1,6}|\.\d{1,6})?) ([a-z]+(?:/[a-z]+)?)")
QUERY=re.compile(r"(total|remaining|product|rate) ([a-z]) ([a-z]) in ([a-z]+(?:/[a-z]+)?)")
SYM={"total":"+","remaining":"-","product":"*","rate":"/"}


@dataclass(frozen=True)
class Quantity:
    value:Q
    dim:tuple


def spec(u):
    xs=u.split("/")
    if len(xs)>2 or any(x not in U for x in xs):
        raise Unsupported("unknown_unit")
    d,s=U[xs[0]]
    if len(xs)==2:
        d2,s2=U[xs[1]]
        d=tuple(a-b for a,b in zip(d,d2,strict=True))
        s/=s2
    return d,s


def combine(a,b,op):
    if op in "+-":
        if a.dim!=b.dim:
            raise Unsupported("dimension_mismatch")
        base=a.value+b.value if op=="+" else a.value-b.value
        d=a.dim
    else:
        if op=="/" and b.value==0:
            raise Unsupported("zero_denominator")
        d=tuple(x+(y if op=="*" else -y) for x,y in zip(a.dim,b.dim,strict=True))
        base=a.value*b.value if op=="*" else a.value/b.value
    return Quantity(base,d)


def solve(text,mode="scaled"):
    if not isinstance(text,str) or len(text)>260:
        raise Unsupported("input_limit")
    f=text.split("; ")
    if not 3<=len(f)<=5:
        raise Unsupported("clauses")
    m=QUERY.fullmatch(f[-1])
    if not m:
        raise Unsupported("query")
    op,x,y,target=m.groups()
    if x==y:
        raise Unsupported("same_source")
    entries={}
    for clause in f[:-1]:
        m=CLAUSE.fullmatch(clause)
        if not m:
            raise Unsupported("entry")
        name,n,u=m.groups()
        if name in entries:
            raise Unsupported("duplicate")
        d,s=spec(u)
        entries[name]=Quantity(Q(n)*(s if mode=="scaled" else 1),d if mode!="raw" else (0,0,0,0))
    if x not in entries or y not in entries:
        raise Unsupported("unknown_name")
    value=combine(entries[x],entries[y],SYM[op])
    target_d,scale=spec(target)
    if mode!="raw" and target_d!=value.dim:
        raise Unsupported("target_dimension")
    answer=value.value/(scale if mode=="scaled" else 1)
    if mode=="scaled" and answer*scale!=value.value:
        raise RuntimeError("roundtrip certificate")
    return answer


def rows(seed,n):
    r=random.Random(seed)
    for _ in range(n):
        a,b=r.randint(2,60),r.randint(2,59)
        schemas=[
            ("money",f"a={a} dollar; b={b} cent; total b a in cent",Q(100*a+b)),
            ("duration",f"a={a} hour; b={b} minute; remaining a b in minute",Q(60*a-b)),
            ("distance",f"a={a} mile; b={b} foot; z={b} cent; total b a in foot",Q(5280*a+b)),
            ("rate",f"a={a} dollar; b={b} minute; rate a b in cent/second",Q(100*a,60*b)),
            ("percentage",f"a={a} percent; b={b} mile; product b a in foot",Q(a*b*5280,100)),
            ("use_rate",f"b={b} minute; a={a} cent/second; product a b in dollar",Q(a*b*60,100)),
            ("invalid_add",f"a={a} dollar; b={b} mile; total a b in dollar",None),
            ("invalid_target",f"a={a} mile; b={b} minute; rate a b in hour/foot",None),
            ("invalid_denom",f"a={a} item; b=0 dozen; rate a b in ratio",None),
            ("invalid_name",f"a={a} item; b={b} dozen; total a c in item",None),
        ]
        yield from schemas


def audit():
    t=time.process_time()
    result={}
    for kind,text,expected in rows(25691,48):
        row=result.setdefault(kind,{k:Counter() for k in ("raw","dimension","scaled")})
        for mode,c in row.items():
            c["n"]+=1
            try:answer=solve(text,mode)
            except (Unsupported,ValueError,ArithmeticError):
                c["correct_refusal" if expected is None else "refused"]+=1
                continue
            c["right" if expected==answer else "bad_accept" if expected is None else "wrong"]+=1
    return {"results":result,"seed":25691,"cpu_s":time.process_time()-t,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(),indent=2,sort_keys=True)+"\n")

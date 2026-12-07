"""Small declared-unit equation grammar, with no guessed conversions."""
from dataclasses import dataclass
from fractions import Fraction as Q
import re
from linear_goal import Claim, solve, verify

UNITS = {"g":("mass",1),"kg":("mass",1000),
         "mm":("length",1),"cm":("length",10),"m":("length",1000),
         "s":("time",1),"min":("time",60),"h":("time",3600),
         "cent":("money",1),"dollar":("money",100)}
NAME=r"[a-z][a-z0-9_]{0,23}"
NUM=r"[0-9]{1,18}(?:/[0-9]{1,18})?"
TERM=rf"(?:(?P<coef>{NUM}) \* )?(?P<name>{NAME})"


@dataclass(frozen=True)
class Result:
    status:str
    value:Q|None=None
    unit:str|None=None
    proof:Claim|None=None


def expression(text,units,dimension):
    parts=re.split(r" ([+-]) ",text)
    out={}
    sign=1
    for j,p in enumerate(parts):
        if j%2:
            sign=1 if p=="+" else -1
            continue
        if j==0 and p.startswith("-"):
            sign=-1
            p=p[1:]
        m=re.fullmatch(TERM,p)
        if not m:
            raise ValueError("invalid linear expression")
        if (name:=m["name"]) not in units:
            raise ValueError("undeclared quantity")
        idx,kind=units[name]
        if kind!=dimension:
            raise ValueError("incompatible units")
        out[idx]=out.get(idx,0)+sign*Q(m["coef"] or 1)
    return {i:v for i,v in out.items() if v}


def compile_problem(text):
    if not isinstance(text,str) or len(text)>50000:
        raise ValueError("input size bound")
    units={}
    rows=[]
    goal=None
    numeric=rf"-?{NUM}"
    for raw in text.strip().splitlines():
        line=raw.strip()
        if not line:
            continue
        if goal is not None:
            raise ValueError("find must be last")
        if match:=re.fullmatch(rf"quantity ({NAME}) in ({NAME})",line):
            name,unit=match.groups()
            if name in units or unit not in UNITS or rows:
                raise ValueError("invalid or misplaced declaration")
            units[name]=(len(units),UNITS[unit][0])
        elif match:=re.fullmatch(rf"(.+) = ({numeric}) ({NAME})",line):
            lhs,rhs,unit=match.groups()
            if unit not in UNITS:
                raise ValueError("unrecognized unit")
            dim,ratio=UNITS[unit]
            rows.append((expression(lhs,units,dim),Q(rhs)*ratio))
        elif match:=re.fullmatch(rf"find (.+) in ({NAME})",line):
            lhs,unit=match.groups()
            if unit not in UNITS:
                raise ValueError("unrecognized unit")
            dim,ratio=UNITS[unit]
            goal=(expression(lhs,units,dim),unit,ratio)
        else:
            raise ValueError("unsupported clause")
    if goal is None or not units:
        raise ValueError("no quantity or goal")
    return len(units),tuple(rows),*goal


def run(text):
    try:
        n,rows,query,unit,ratio=compile_problem(text)
        claim=solve(n,rows,query)
        if not verify(n,rows,query,claim):
            raise ArithmeticError("independent certificate did not replay")
    except (ValueError,ZeroDivisionError,OverflowError):
        return Result("unsupported")
    val=claim.answer/ratio if claim.status=="proved" else None
    return Result(claim.status,val,unit,claim)

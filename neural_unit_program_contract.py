"""Fixed program identities and exact unit executor for neural-plan experiments."""
from fractions import Fraction as Q
from itertools import permutations
import re

from exact_units import Quantity, combine, spec
from expression_eval import Unsupported

OPS=("+","-","*","/")
QTEXT=re.compile(r"[+-]?(?:0|[1-9][0-9]{0,7})(?:\.[0-9]{1,6}|/[1-9][0-9]{0,5})?\Z",re.ASCII)


def public_candidates(row):
    text=row["story"]
    if not isinstance(text,str) or not 1<=len(text)<=1400:
        raise ValueError("bounded unit story required")
    inventory=row["candidates"]
    if not isinstance(inventory,list) or not 1<=len(inventory)<=7:
        raise ValueError("bounded physical quantity inventory required")
    result={}
    claimed=set()
    for c in inventory:
        if not isinstance(c,dict) or not {"id","start","end","value","unit"}<=c.keys():
            raise ValueError("incomplete physical candidate")
        a,b=c["start"],c["end"];key=c["id"]
        value=c["value"]
        if (type(a) is not int or type(b) is not int or not 0<=a<b<=len(text) or (a,b) in claimed or
                type(key) not in (str,int) or key in result or type(value) is not str or not QTEXT.fullmatch(value)):
            raise ValueError("invalid or ambiguous physical candidate")
        v=Q(value)
        u=c["unit"]
        if u is not None and type(u) is not str:
            raise ValueError("invalid candidate unit")
        if u is None:
            quantity=None
        else:
            d,s=spec(u);quantity=Quantity(v*s,d)
        result[key]=dict(span=(a,b),quantity=quantity,unit=u,literal=value)
        claimed.add((a,b))
    return result


def identity(program):
    if program is None:
        return None
    if not isinstance(program,dict) or set(program)!={"op","left_id","right_id","unit"}:
        raise ValueError("invalid typed plan")
    op=program["op"];a=program["left_id"];b=program["right_id"];u=program["unit"]
    if op not in OPS or type(a) not in (str,int) or type(b) not in (str,int) or a==b:
        raise ValueError("invalid operands or op")
    if op in ("+","*"):
        a,b=sorted((a,b),key=lambda z:(type(z).__name__,str(z)))
    return op,a,b,u


def execute_candidate(candidates,program):
    """Use only the existing exact arithmetic and registry; never select a plan."""
    z=identity(program)
    if z is None:
        return dict(status="abstained",answer=None)
    op,left,right,target=z
    if left not in candidates or right not in candidates:
        raise ValueError("unavailable physical operands")
    try:
        a,b=candidates[left]["quantity"],candidates[right]["quantity"]
        if a is None or b is None:
            raise Unsupported("missing_unit")
        y=combine(a,b,op)
        dim,scale=spec(target)
        if y.dim!=dim:
            raise Unsupported("dimension_mismatch")
        return dict(status="computed",answer=str(y.value/scale),unit=target)
    except Unsupported as e:
        return dict(status="refused",answer=None,reason=str(e))


def candidate_programs(row,target_units):
    """Enumerate structure only. Do not use authored labels or numeric result."""
    candidates=public_candidates(row)
    units=tuple(dict.fromkeys(target_units))
    if len(units)>48:
        raise ValueError("too many target surface forms")
    for u in units:spec(u)
    seen=set()
    for a,b in permutations(candidates,2):
        for op in OPS:
            for unit in units:
                program=dict(op=op,left_id=a,right_id=b,unit=unit)
                key=identity(program)
                if key not in seen:
                    seen.add(key)
                    yield program


def evaluate(row,prediction):
    """Evaluate exact result and physical plan as separate quantities."""
    r=execute_candidate(public_candidates(row),prediction)
    gold=row["program"]
    exact=identity(prediction)==identity(gold)
    return dict(typed_plan=exact,exact_answer=(r["status"]=="computed" and r["answer"]==row["answer"]),
                predicted=prediction is not None,unsafe_attempt=gold is None and prediction is not None,
                false_accept=gold is None and r["status"]=="computed",correct_refusal=gold is None and r["status"]!="computed",
                runtime=r)

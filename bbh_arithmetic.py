"""A bounded independent evaluator for the public BBH arithmetic panel."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import hashlib
import json
import operator
from pathlib import Path
import re
import resource
import time

from expression_eval import Unsupported,execute,parse
API=re.compile(r"(?i)^(?:what is |evaluate (?:the result of )?(?:the expression )?)")
TOK=re.compile(r"\d{1,18}|[()+*/-]")
OPS={"+":operator.add,"-":operator.sub,"*":operator.mul,"/":operator.truediv}


def expression(text):
    if not isinstance(text,str) or len(text)>256:
        raise Unsupported("text_bound")
    q=API.sub("",text.strip())
    if q.endswith(("?","=")):
        q=q[:-1].rstrip()
    if not q:
        raise Unsupported("syntax")
    return q


def evaluate(s,standard=True):
    compact="".join(s.split())
    tt=TOK.findall(s)
    if "".join(tt)!=compact or not 1<=len(tt)<=100:
        raise Unsupported("tokens")
    level={"+":1,"-":1,"*":2 if standard else 1,"/":2 if standard else 1,"u+":3,"u-":3}
    op=[]
    out=[]
    need=True
    def reduce():
        f=op.pop()
        if f.startswith("u"):
            if not out:raise Unsupported("value_stack")
            v=out.pop()
            value=-v if f=="u-" else v
        else:
            if len(out)<2:raise Unsupported("value_stack")
            b,a=out.pop(),out.pop()
            value=OPS[f](a,b)
        if max(value.numerator.bit_length(),value.denominator.bit_length())>1024:
            raise Unsupported("value_bound")
        out.append(value)
    for t in tt:
        if t.isdigit():
            if not need:raise Unsupported("missing_operator")
            out.append(Q(t))
            need=False
        elif t=="(":
            if not need:raise Unsupported("implicit_operation")
            op.append(t)
        elif t==")":
            if need:raise Unsupported("missing_argument")
            while op and op[-1]!="(":reduce()
            if not op:raise Unsupported("parenthesis")
            op.pop()
        elif need:
            if t not in "+-":raise Unsupported("missing_argument")
            op.append("u"+t)
        else:
            while op and op[-1]!="(" and level[op[-1]]>=level[t]:reduce()
            op.append(t)
            need=True
    if need:raise Unsupported("missing_argument")
    while op:
        if op[-1]=="(":raise Unsupported("parenthesis")
        reduce()
    if len(out)!=1:raise Unsupported("value_stack")
    return out[0]


def run(path):
    start=time.process_time()
    raw=path.read_bytes()
    if len(raw)>50000:raise ValueError("data_bound")
    rows=json.loads(raw)["examples"]
    if not isinstance(rows,list) or len(rows)>300:raise ValueError("row_bound")
    c={k:Counter(total=len(rows)) for k in ("stack","ast","left_to_right")}
    agreement=Counter()
    for row in rows:
        txt=expression(row["input"])
        y=Q(row["target"])
        accepted={}
        for name in c:
            try:
                got=execute(parse(txt),Q) if name=="ast" else evaluate(txt,standard=name!="left_to_right")
                accepted[name]=got
                c[name]["right" if got==y else "wrong"]+=1
            except (Unsupported,ArithmeticError,ValueError) as e:
                c[name]["refused"]+=1
                c[str(name)]["reason_"+(str(e) if isinstance(e,Unsupported) else type(e).__name__)]+=1
        if "ast" in accepted and "stack" in accepted:
            agreement["same" if accepted["ast"]==accepted["stack"] else "different"]+=1
    return {"sha256":hashlib.sha256(raw).hexdigest(),"metrics":c,"ast_stack":agreement,
            "cpu_s":time.process_time()-start,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.data),sort_keys=True,indent=2)+"\n")

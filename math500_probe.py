"""Frozen specialist coverage and proof-snippet audit on the official 500 problems."""
from __future__ import annotations
import argparse
import json
import re
import resource
import time
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path

from bounded_functions import solve as composed
from expression_eval import Unsupported, execute, parse
from linear_system_2 import solve_system
from word_bridge import execute as word_exec, keyword, parse as word_parse

SOURCE_REF="7ecc794703b2877f63226f2477a49b34f9b25163"
SOURCE_SHA="35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
FULL_MATH=re.compile(r"\$(?P<body>[^$\n]{1,260})\$")
CALC_MATH=re.compile(r"(?i)(what is (?:the value of )?|calculate |evaluate |work out )\$([^$\n]{1,260})\$([.?]?)")
SOLVE_MATH=re.compile(r"Solve \$([^$\n]{1,260})\$ for \$([a-z])\$\.")
SOLVE_2D=re.compile(r"Solve (.+,.+) for ([a-z])\.")
TEX_FRAC=re.compile(r"\\(?:dfrac|tfrac|frac)\{(-?\d{1,24})\}\{(-?\d{1,24})\}")
GOLD_NUM=re.compile(r"[-+]?\d{1,24}(?:(?:\.\d{1,24})|(?:/\d{1,24}))?")
SNIPPET=re.compile(r"\$([^$\n]{1,300})\$")


def reduced_tex(s):
    s=s.replace(r"\left","").replace(r"\right","").replace(r"\cdot","*").replace(r"\times","*")
    return TEX_FRAC.sub(lambda m:f"({m[1]}/{m[2]})",s)


def normalize(q):
    m=FULL_MATH.fullmatch(q)
    if m:
        return reduced_tex(m["body"])
    m=CALC_MATH.fullmatch(q)
    if m:
        return m[1]+reduced_tex(m[2])+m[3]
    m=SOLVE_MATH.fullmatch(q)
    if m:
        return "Solve "+reduced_tex(m[1])+" for "+m[2]+"."
    return q


def gold_value(s):
    s=s.strip()
    m=TEX_FRAC.fullmatch(s.lstrip("-"))
    if m:
        return Q(-1 if s.startswith("-") else 1)*Q(int(m[1]),int(m[2]))
    return Q(s) if GOLD_NUM.fullmatch(s) else None


def route(q,tex=False):
    if tex:
        q=normalize(q)
    for label,action in [
        ("expression",lambda:execute(parse(q),Q)),
        ("linear",lambda:composed(q,True)[0]),
        ("linear_2d",lambda:solve_system(SOLVE_2D.fullmatch(q)[1],{},None).get(SOLVE_2D.fullmatch(q)[2]) if SOLVE_2D.fullmatch(q) else None)]:
        try:
            v=action()
            if v is not None:
                return v,label
        except (Unsupported,ArithmeticError):
            continue
    return None,None


def proof_audit(solution):
    counts=Counter()
    for s in SNIPPET.findall(solution):
        if "=" not in s:
            continue
        counts["equations"]+=1
        a=reduced_tex(s).split("=")
        if len(a)!=2:
            counts["unsupported"]+=1
            continue
        try:
            left,right=(execute(parse(expr),Q) for expr in a)
        except (Unsupported,ArithmeticError):
            counts["unsupported"]+=1
        else:
            counts["equal" if left==right else "unequal"]+=1
    return counts


def compare(rows):
    modes=["strict","strict_tex","old_keywords"]
    results={m:{"total":Counter(),"subjects":{}} for m in modes}
    proofs=Counter()
    meta=Counter()
    t=time.process_time()
    for e in rows:
        q=e["problem"]
        g=gold_value(e["answer"])
        meta["n"]+=1
        meta["numeric_gold"]+=g is not None
        z=proof_audit(e["solution"])
        proofs.update(z)
        proofs["problems_with_verified_equality"]+=z["equal"]>0
        for mode in modes:
            if mode=="old_keywords":
                _,nums,pc=word_parse(q)
                pred=word_exec(keyword(q),nums,pc)
                how=None
            else:
                pred,how=route(q,mode=="strict_tex")
            row=results[mode]
            subject=row["subjects"].setdefault(e["subject"],Counter())
            for s in (row["total"],subject):
                s["n"]+=1
                if pred is None:
                    s["abstained"]+=1
                elif g is None:
                    s["returned_non_numeric_gold"]+=1
                else:
                    s["correct" if pred==g else "wrong"]+=1
                if how:
                    s[how]+=1
    return {"source_ref":SOURCE_REF,"sha256":SOURCE_SHA,"results":results,"meta":meta,
            "proof_audit_not_inference":proofs,"cpu_s":time.process_time()-t,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


def load(path):
    b=path.read_bytes()
    if len(b)>4_000_000 or sha256(b).hexdigest()!=SOURCE_SHA:
        raise ValueError("not the frozen official snapshot")
    rows=[json.loads(line) for line in b.splitlines()]
    if len(rows)!=500 or len({r["unique_id"] for r in rows})!=500:
        raise ValueError("not 500 distinct official records")
    return rows


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    args.out.write_text(json.dumps(compare(load(args.dataset)),indent=2)+"\n")

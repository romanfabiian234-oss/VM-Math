"""Evaluate long raw equations and exact transfers between two equivalent forms."""
import argparse
import ast
from fractions import Fraction
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from audit_inverse_raw import audit, exact_shape
from train_value_support_verifier import atom
from vm_inverse_deep_data import cases


KEYS = ("id","equation","status","answer","reason")


def digest(rows):
    return sha256(json.dumps(rows,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()


def check_label(row):
    """Independent exact evaluator for offline preflight only."""
    value=Fraction(row["answer"])
    def evaluate(node):
        if isinstance(node,ast.Name) and node.id=="x":return value
        if isinstance(node,ast.Constant) and type(node.value) is int and 0<=node.value<=30:
            return Fraction(node.value)
        if isinstance(node,ast.BinOp):
            a,b=evaluate(node.left),evaluate(node.right)
            op=type(node.op)
            if op is ast.Add:return a+b
            if op is ast.Sub:return a-b
            if op is ast.Mult:return a*b
            if op is ast.Div:return a/b
        raise ValueError("outside independent evaluator")
    a,b=(evaluate(ast.parse(side.strip(),mode="eval").body) for side in row["equation"].split("="))
    return a==b


def panels():
    raw=cases()
    if not all(check_label(x) for x in raw if x["status"]=="unique"):
        raise ValueError("invalid independent exact label")
    project=[{k:x[k] for k in KEYS} for x in raw]
    depths=Counter(str(len(exact_shape(x["equation"])[0])) for x in raw if x["status"]=="unique")
    return raw,project,dict(seal=digest(raw),audit_input_sha=digest(project),depths=depths,
                           families=Counter(x["family"] for x in raw))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--parser-seed",type=int,choices=(7,23,41),default=7)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--seal",action="store_true")
    for k in ("local","context","out"):p.add_argument("--"+k,type=Path)
    a=p.parse_args();raw,rows,seals=panels()
    if a.seal:
        print(json.dumps(seals,indent=2))
    elif a.out and a.local and a.context:
        expected=json.loads(Path("reports/neural-inverse-deep-seal.json").read_text())
        if digest(seals)!=digest(expected):
            raise ValueError("changed sealed deep panel")
        z=audit(a,rows=rows,fixture_sha=seals["audit_input_sha"])
        buckets=defaultdict(lambda:defaultdict(list))
        for r,audit0 in zip(raw,z["details"],strict=True):
            if r["status"]!="unique":
                continue
            for k, p in audit0["policies"].items():
                buckets[k][r["parent"]].append(bool(p["valid_exact"]))
        paired={}
        for mode,w in buckets.items():
            if len(w)!=16 or any(len(v)!=2 for v in w.values()):
                raise ValueError("malformed equivalent pair")
            paired[mode]=dict(both=sum(all(v) for v in w.values()),one=sum(sum(v)==1 for v in w.values()),
                              none=sum(not any(v) for v in w.values()))
        z.update(sealed=seals,paired=paired)
        atom(a.out,z)
        print(json.dumps(paired))
    else:p.error("explicit weights and out required")

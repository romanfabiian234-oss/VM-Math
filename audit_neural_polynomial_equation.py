"""Audit full compiled equation solutions. Scalar Fraction oracle is audit-only."""
import argparse
import ast
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path
from time import perf_counter, process_time

import torch

from audit_adaptive_rational_input import load_stack
from experimental_neural_mobius import solve as baseline
from experimental_neural_polynomial_equation import solve_equation, load_compiler
from experimental_neural_inverse import format_value
from train_value_support_verifier import atom
from vm_inverse_policy import load_policy
from vm_math_affine_neural_expression import parser_for
from vm_neural_radical_oracle import equal_radical, _substitute
from vm_root_digit_policy import compile_policy, load_policy as load_digits


def coeff(n):
    if isinstance(n, ast.Name) and n.id == "x":
        return (Q(0), Q(1), Q(0))
    if isinstance(n, ast.Constant) and type(n.value) is int and 0 <= n.value <= 30:
        return (Q(n.value), Q(0), Q(0))
    if not isinstance(n, ast.BinOp):
        raise ValueError("unsupported_syntax")
    a,b=coeff(n.left),coeff(n.right)
    op=type(n.op)
    if op is ast.Add:
        return tuple(x+y for x,y in zip(a,b,strict=True))
    if op is ast.Sub:
        return tuple(x-y for x,y in zip(a,b,strict=True))
    if op is ast.Div:
        if any(b[1:]):
            raise ValueError("variable_denominator")
        if not b[0]:
            raise ValueError("division_by_zero")
        return tuple(x/b[0] for x in a)
    if op is not ast.Mult:
        raise ValueError("unsupported_syntax")
    c=[Q(0)]*5
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            c[i+j]+=x*y
    if any(c[3:]):
        raise ValueError("degree_overflow")
    return tuple(c[:3])


def oracle(text):
    if not isinstance(text,str) or not text.isascii() or text.count("=")!=1 or len(text)>660:
        return "refused", [], "equation_bound",None
    try:
        trees=tuple(ast.parse(s.strip(),mode="eval").body for s in text.split("="))
        if not any(isinstance(x,ast.Name) for t in trees for x in ast.walk(t)):
            raise ValueError("no_variable")
        l,r=map(coeff,trees)
    except SyntaxError:
        return "refused", [], "incomplete",None
    except ValueError as e:
        return "refused", [], str(e),None
    c,b,a=(x-y for x,y in zip(l,r,strict=True))
    if not a:
        if b:
            return "unique", [str(-c/b)],None,trees
        return ("none" if c else "identity"),[],None,trees
    d=b*b-4*a*c
    if d<0:
        return "none",[],None,trees
    n,z=isqrt(d.numerator),isqrt(d.denominator)
    if n*n!=d.numerator or z*z!=d.denominator:
        return "two_irrational",[(str(-b/(2*a)),str(s/(2*a)),str(d)) for s in (-1,1)],None,trees
    roots=sorted(set((-b+s*Q(n,z))/(2*a) for s in (-1,1)))
    return ("unique" if len(roots)==1 else "two"),list(map(str,roots)),None,trees


def roots_equal(status,a,b):
    if len(a)!=len(b):
        return False
    if status=="two_irrational":
        return all(sum(equal_radical(x,y) for y in b)==1 for x in a) and all(
                   sum(equal_radical(x,y) for x in a)==1 for y in b)
    return sorted(map(Q,a))==sorted(map(Q,b))


def pack(result):
    rs=list(result.get("solutions") or [])
    if not rs and result["status"]=="unique" and result.get("value") is not None:
        rs=[result["value"]]
    rad=result.get("radical_solutions") or []
    if rs and rad:
        raise ValueError("mixed result contract")
    if rad:
        d=format_value(result["discriminant"])
        return [(format_value(x),format_value(y),d) for x,y in rad]
    return [format_value(v) for v in rs]


def substitute_matches(trees,roots,status):
    if not roots:
        return True
    if status=="two_irrational":
        args=[(Q(p),Q(q),Q(d)) for p,q,d in roots]
    else:
        args=[(Q(p),Q(0),Q(0)) for p in roots]
    try:
        return all(_substitute(trees[0],(p,q),d)==_substitute(trees[1],(p,q),d) for p,q,d in args)
    except (ValueError,ZeroDivisionError):
        return False


def audit(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    raw=a.fixture.read_bytes()
    seal=sha256(raw).hexdigest()
    if seal!=a.expect_sha:
        raise ValueError("sealed equations changed")
    rows=json.loads(raw)["rows"]
    if (len(rows)<1 or len({r["id"] for r in rows})!=len(rows) or (not a.smoke and len(rows)<12)):
        raise ValueError("coverage inventory")
    metadata=json.loads(a.compiler_manifest.read_text())
    matches=[r for r in metadata if r["arm"]=="local" and r["seed"]==a.seed]
    if len(matches)!=1:
        raise ValueError("compiler checkpoint manifest")
    rec=matches[0]["weights"]
    if (sha256(a.compiler.read_bytes()).hexdigest()!=rec["sha256"] or a.compiler.stat().st_size!=rec["bytes"]):
        raise ValueError("compiler checkpoint seal")
    model,_=load_compiler(a.compiler)
    _,b,r,*_=load_stack(a.stack,a.seed)
    inv,meta=load_policy(a.inverse)
    digit,dmeta=load_digits(a.digits)
    if meta["seed"]!=a.seed or dmeta["seed"]!=a.seed:
        raise ValueError("different frozen checkpoints")
    table=compile_policy(digit)
    choose=lambda x:table[x]
    syn=parser_for(7 if a.seed==37 else 23)
    methods=("baseline","compiler")
    total={m:Counter() for m in methods};details=[];t=process_time()
    for j,row in enumerate(rows):
        e=row["equation"]; status,answers,why,trees=oracle(e)
        if status!=row["status"] or not roots_equal(status,answers,row["answer"]) or why!=row.get("reason"):
            raise ValueError(f"independent panel disagreement {row['id']}: {(status,answers,why)}")
        here={}
        for m in methods[j%2:]+methods[:j%2]:
            start=perf_counter()
            if m=="baseline":
                result=baseline(e,syn,inv,b,r,width=24,identity_fast=True,root_choose=choose,radical=True,
                                radical_fast=True,primitive_cross=True,radical_conjugate=True)
            else:
                sid=int.from_bytes(sha256(row["id"].encode()).digest()[:8],"little")
                result=solve_equation(e,syn,model,b,r,width=24,root_choose=choose,address_seed=sid)
            elapsed=perf_counter()-start
            got=pack(result);state=result["status"]
            if (got and not result.get("forward_verified")) or (state in ("refused","none","identity") and got):
                raise ValueError("uncertified/partial result leaked: "+row["id"])
            proof=bool(result.get("forward_verified"))
            hit=state==status and roots_equal(status,got,answers)
            if hit and got and not substitute_matches(trees,got,status):
                raise ValueError("matched root failed independent raw-expression substitution")
            rejected=status=="refused" and state=="refused"
            unsafe=state!="refused" and not hit
            exact_reason=rejected and result["reason"]==why
            total[m].update(total=1,exact=hit,unsafe=unsafe,valid=status!="refused",
                            valid_exact=hit and status!="refused",exact_refusal=rejected,
                            same_refusal_reason=exact_reason,refused=state=="refused",
                            full_wall_seconds=elapsed,root_certified=proof and bool(got))
            here[m]=dict(status=state,reason=result["reason"],answers=got,elapsed=elapsed,
                         forwards_verified=proof,hit=hit,unsafe=unsafe,
                         proof=result.get("proof") if m=="compiler" else {
                             "calls":result.get("arithmetic_calls"),"radical_calls":result.get("radical_arithmetic_calls")})
        details.append(dict(id=row["id"],pair=row.get("pair"),expected=status,
                            answers=answers,reason=why,family=row["family"],modes=here))
        print(row["id"],status,*(here[m]["status"] for m in methods),flush=True)
    grouped={}
    for x in details:
        if x["pair"] and x["expected"]!="refused":
            grouped.setdefault(x["pair"],[]).append(x)
    pair_counts={m:sum(all(x["modes"][m]["hit"] for x in lane) for lane in grouped.values()) for m in methods}
    lost=[x["id"] for x in details if x["expected"]!="refused" and
          x["modes"]["baseline"]["hit"] and not x["modes"]["compiler"]["hit"]]
    gate=total["compiler"]["unsafe"]==0 and not lost and 10*pair_counts["compiler"]>=9*len(grouped)
    report=dict(seed=a.seed,fixture_sha256=seal,compiler_sha256=rec["sha256"],results=total,details=details,
                pair_count=len(grouped),exact_pairs=pair_counts,lost=lost,gate=gate,smoke=a.smoke,
                cpu_seconds=process_time()-t)
    atom(a.out,report)
    if a.smoke and not gate:
        raise ValueError("synthetic equation gate failed; see audit report")
    print(json.dumps(dict(gate=gate,exact_pairs=pair_counts,pair_count=len(grouped),results=total)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("fixture","compiler","inverse","digits","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--compiler-manifest",type=Path,default=Path("reports/neural-polynomial-pointer-checkpoints.json"))
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--expect-sha",required=True)
    p.add_argument("--smoke",action="store_true")
    audit(p.parse_args())

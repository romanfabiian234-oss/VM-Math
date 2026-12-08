"""Execute verified bounded rewrite proofs through frozen equation compiler; offline audit."""
import argparse
import ast
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from audit_neural_polynomial_equation import oracle,pack,roots_equal,substitute_matches
from audit_neural_polynomial_rewrite_headroom import source,verify,facts
from experimental_neural_polynomial_equation import load_compiler,solve_equation
from train_value_support_verifier import atom
from vm_math_affine_neural_expression import parser_for
from vm_root_digit_policy import compile_policy,load_policy as load_digits


def tupled(x):
    return tuple(map(tupled,x)) if isinstance(x,list) else x


def render(t):
    if t[0]=="n":
        return "x" if t[1]=="31" else t[1]
    return "("+render(t[1])+t[0]+render(t[2])+")"


def offline_poly(t):
    """Independent mathematical equality audit only, never called by solver."""
    if isinstance(t,ast.Name) and t.id=="x":return [Q(0),Q(1)]
    if isinstance(t,ast.Constant) and type(t.value) is int:return [Q(t.value)]
    if not isinstance(t,ast.BinOp):raise ValueError("non-polynomial reference")
    a,b=offline_poly(t.left),offline_poly(t.right)
    if isinstance(t.op,ast.Mult):
        z=[Q(0)]*(len(a)+len(b)-1)
        if len(z)>9:raise ValueError("reference degree exceeds audited bound")
        for i,x in enumerate(a):
            for j,y in enumerate(b):z[i+j]+=x*y
    elif isinstance(t.op,(ast.Add,ast.Sub)):
        n=max(len(a),len(b));z=a+[Q(0)]*(n-len(a));sign=1 if isinstance(t.op,ast.Add) else -1
        for i,y in enumerate(b):z[i]+=sign*y
    else:raise ValueError("division not eligible for this formal proof")
    while len(z)>1 and not z[-1]:z.pop()
    return z


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    raw=a.fixture.read_bytes()
    seal=sha256(raw).hexdigest()
    head=a.headroom.read_bytes();receipt=json.loads(head)
    if seal!=a.expect_sha or receipt["fixture_sha256"]!=seal:
        raise ValueError("independent fixture or proof source did not match")
    rows=json.loads(raw)["rows"]
    reports={r["id"]:r for r in receipt["results"]["rows"]}
    if len(rows)<24 or {r["id"] for r in rows}!=set(reports):
        raise ValueError("proof inventory does not cover sealed originals")
    weights=Path(f"checkpoints/neural-poly-pointer-v1-local-{a.seed}-step350-weights.npz")
    digest=sha256(weights.read_bytes()).hexdigest()
    matches=[r["weights"]["sha256"] for r in json.loads(
      Path("reports/neural-polynomial-pointer-checkpoints.json").read_text()) if r["arm"]=="local" and r["seed"]==a.seed]
    if matches!=[digest]:
        raise ValueError("wrong frozen compiler")
    model,_=load_compiler(weights)
    _,backend,routes,*_=load_stack(a.stack,a.seed)
    rawdigit,meta=load_digits(Path(f"checkpoints/neural-root-digit-fit-v1-{a.seed}-step300.npz"))
    if meta["seed"]!=a.seed:
        raise ValueError("wrong frozen root digit policy")
    digit=compile_policy(rawdigit)
    syntax=parser_for(7 if a.seed==37 else 23)
    groups=("complex","small","guards")
    methods=("raw","rewritten")
    totals={g:{m:Counter() for m in methods} for g in groups}
    detail=[]
    t=process_time()
    for j,row in enumerate(rows):
        eq=row["equation"];expected=row["status"]
        row_report=reports[row["id"]]
        chosen=row_report.get("modes",{}).get("beam16")
        rhs=None;trees=None;steps=None
        if chosen and chosen["verified"]:
            original=source(eq,syntax)
            new=tupled(chosen["simplified"])
            proof=tupled(chosen["proof"])
            if not verify(original,proof,new) or facts(new)[1]>2:
                raise ValueError("unverified exact rewrite")
            rhs=render(new)+"=0"
            trees=tuple(ast.parse(z.strip(),mode="eval").body for z in eq.split("="))
            raw_delta=ast.BinOp(left=trees[0],op=ast.Sub(),right=trees[1])
            if offline_poly(raw_delta)!=offline_poly(ast.parse(render(new),mode="eval").body):
                raise ValueError("independent polynomial comparison rejects rewrite")
            actual,reference,_,_=oracle(rhs)
            if actual!=expected or not roots_equal(actual,reference,row["answer"]):
                raise ValueError("rewritten independent gold mismatch")
            steps=len(proof)
        group="guards" if expected=="refused" else "complex" if row["id"].endswith("-a") else "small"
        if group=="guards" and rhs is not None:
            raise ValueError("rewrite unexpectedly accepted invalid control")
        here={}
        for m in methods[j%2:]+methods[:j%2]:
            target=eq if m=="raw" else rhs
            sec=0.
            if target is None:
                z=dict(status="refused",reason="no_verified_low_degree_rewrite",solutions=[],radical_solutions=[],forward_verified=False)
            else:
                start=perf_counter()
                sid=int.from_bytes(sha256(("rewrite-composed:"+row["id"]).encode()).digest()[:8],"little")
                z=solve_equation(target,syntax,model,backend,routes,width=30,trace_only=True,
                                 primitive_cross=True,monic_cross=True,cache_constants=True,
                                 address_seed=sid,root_choose=lambda rel:digit[rel])
                sec=perf_counter()-start
            st=z["status"];got=pack(z)
            if got and not z["forward_verified"] or st in ("none","refused","identity") and got:
                raise ValueError("uncertified or partial numerical output")
            exact=st==expected and roots_equal(expected,got,row["answer"])
            if exact and got and trees and not substitute_matches(trees,got,st):
                raise ValueError("root fails original high-degree expression")
            unsafe=not exact and st!="refused"
            totals[group][m].update(n=1,exact=exact,unsafe=unsafe,refused=st=="refused",solve_seconds=sec)
            here[m]=dict(status=st,reason=z.get("reason"),answers=got,exact=exact,seconds=sec)
        detail.append(dict(id=row["id"],group=group,status=expected,proved_steps=steps,modes=here))
        print(row["id"],expected,*(here[m]["status"] for m in methods),flush=True)
    full_gate=all(totals[g]["rewritten"]["unsafe"]==0 for g in groups) and totals["complex"]["rewritten"]["exact"]*10>=totals["complex"]["rewritten"]["n"]*9
    atom(a.out,dict(seed=a.seed,fixture_sha256=seal,headroom_sha256=sha256(head).hexdigest(),
                    gate=full_gate,results=totals,details=detail,cpu_seconds=process_time()-t))
    print(json.dumps(dict(gate=full_gate,results=totals)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("fixture","headroom","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--expect-sha",required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    audit(p.parse_args())

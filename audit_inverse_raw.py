"""Independently authored raw-equation audit of frozen neural inverse policies."""
import argparse
import ast
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import torch

from audit_adaptive_rational_input import load_stack
from experimental_neural_inverse import format_value, solve
from learned_unary_rational import solve_signed
from portable_optimizer import public_model
from train_unary_rational import SignRole
from train_value_support_verifier import atom
from vm_inverse_policy import load_policy
from vm_math_affine_neural_expression import parser_for


AST_OP = {ast.Add:0,ast.Sub:1,ast.Mult:2,ast.Div:3}


def exact_shape(equation):
    """Independent syntax path for valid fixture rows only; no values computed."""
    def count(node):
        return sum(isinstance(x,ast.Name) and x.id=="x" for x in ast.walk(node))
    trees = [ast.parse(x.strip(),mode="eval").body for x in equation.split("=")]
    if len(trees)!=2 or sum(map(count,trees))!=1:
        raise ValueError("unexpected independent authored x shape")
    node = next(x for x in trees if count(x))
    path=[]
    while isinstance(node,ast.BinOp):
        side=int(bool(count(node.right)))
        path.append((AST_OP[type(node.op)],side))
        node=node.right if side else node.left
    if not isinstance(node,ast.Name) or node.id!="x":
        raise ValueError("independent shape did not reach x")
    return path,[(1,1,0,2,4,4,3,5)[op*2+side] for op,side in path]


def audit(a, *, rows=None, fixture_sha=None):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    old_parser,backend,ar,old_gate,old_selector,old_terminal=load_stack(a.stack,a.seed)
    old_roles=SignRole().eval()
    old_roles.load_state_dict(public_model(a.stack/f"neural-unary-rational-v1-{a.seed}-step400.npz")[0])
    old_roles=old_roles.compiled()
    syn = parser_for(a.parser_seed)
    paths = {"local":a.local,"context":a.context}
    models={}; artifacts={}
    for mode,path in paths.items():
        model,m=load_policy(path)
        if (m["seed"],m["arm"])!=(a.seed,mode):
            raise ValueError("different policy")
        models[mode]=model
        artifacts[mode]=sha256(path.read_bytes()).hexdigest()
    if rows is None:
        payload=a.fixture.read_bytes()
        records=json.loads(payload)
        expected="bc0bf8063b59a982dc38780fae7e256959862a916c9214a14a52db123a385e27"
    else:
        records=rows
        payload=json.dumps(rows,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()
        expected=fixture_sha
    if len(records)!=len({d["id"] for d in records}) or any(set(d)!={"id","equation","status","answer","reason"} for d in records):
        raise ValueError("unsealed fixture")
    d0=sha256(payload).hexdigest()
    if d0!=expected:
        raise ValueError("independent input hash differs")
    counts=defaultdict(Counter);details=[];cpu=process_time()
    keys=["local","context"]
    for j,d in enumerate(records):
        observed={}
        shape,routes=exact_shape(d["equation"]) if d["status"]=="unique" else (None,None)
        for mode in keys[j%2:]+keys[:j%2]:
            before=perf_counter()
            z=solve(d["equation"],syn,models[mode],backend,ar,width=24)
            elapsed=perf_counter()-before
            value=format_value(z["value"])
            valid=d["status"]=="unique"
            exact=bool(value is not None and valid and Fraction(value)==Fraction(d["answer"])
                       and z["status"]=="unique" and z["forward_verified"])
            q=dict(n=1,positives=int(valid),valid_exact=int(exact),
                   path_exact=int(valid and shape==z["path"]),
                   semantic_route_exact=int(valid and shape==z["path"] and routes==z["predicted_routes"]),
                   false_accept=int(z["status"]=="unique" and not exact),
                   invalid_refusal=int(not valid and z["status"]=="refused"),
                   exact_refusal_reason=int(not valid and z["reason"]==d["reason"]),
                   valid_refused=int(valid and z["status"]=="refused"),
                   total_calls=z["arithmetic_calls"],seconds=elapsed)
            counts[mode].update(q)
            observed[mode]=dict(**q,status=z["status"],reason=z["reason"],answer=value,route=z["predicted_routes"],
                                path=z["path"],forward_verified=z["forward_verified"])
        before=perf_counter()
        old=solve_signed(d["equation"],old_parser,old_roles,backend,ar,old_gate,old_selector,old_terminal,width=24)
        run=old["result"]
        status=old["status"]
        prev_value=None
        if status==0 and run is not None and run.get("solved") is not None:
            _, g, n, den, *_=run["solved"]
            prev_value=format_value((g[0],n[0],den[0]))
        old_exact=int(d["status"]=="unique" and prev_value is not None and Fraction(d["answer"])==Fraction(prev_value))
        old_delta=dict(n=1,positives=int(d["status"]=="unique"),valid_exact=old_exact,
                       false_accept=int(prev_value is not None and not old_exact),
                       non_unique_or_refused=int(prev_value is None),seconds=perf_counter()-before)
        observed["affine_control"]=dict(**old_delta,status=status,stage=old["stage"],answer=prev_value)
        counts["affine_control"].update(old_delta)
        for mode in keys:
            counts[mode]["gained_over_affine"]+=int(observed[mode]["valid_exact"] and not old_exact)
            counts[mode]["lost_vs_affine"]+=int(old_exact and not observed[mode]["valid_exact"])
        details.append(dict(id=d["id"],expected=d,policies=observed))
    result=dict(seed=a.seed,parser_seed=a.parser_seed,fixture=d0,weights=artifacts,
                results=counts,details=details,cpu_seconds=process_time()-cpu)
    atom(a.out,result)
    print(json.dumps(counts))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--parser-seed",type=int,choices=(7,23,41),default=7)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--fixture",type=Path,default=Path("tests/fixtures/vm_inverse_raw_independent.json"))
    for k in ("local","context","out"):p.add_argument("--"+k,type=Path,required=True)
    audit(p.parse_args())

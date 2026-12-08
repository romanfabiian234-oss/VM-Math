"""Opt-in learned rational equations with one variable occurrence per side."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from certified_learned_syntax import build
from discrete_fraction_runtime import presence
from experimental_neural_inverse import _tree, _json_default
from expression_eval import Unsupported
from four_op_register_runtime import execute
from learned_gauss_three import ERR
from vm_inverse_policy import load_policy, predict_routes
from vm_math_affine_neural_expression import normal_form, parser_for


ROOT = Path(__file__).resolve().parent
# Allowed source semantics of each predicted inverse action (op, x-child side).
# Only compare to the prediction as a veto. Never pick a route from the source.
SOURCE = (((1, 0),), ((0, 0), (0, 1)), ((1, 1),),
          ((3, 0),), ((2, 0), (2, 1)), ((3, 1),))


def solve(equation, syntax, model, backend, routes, *, width=24, identity_fast=False,
          quadratic=False, root_choose=None, radical=False, radical_fast=False, primitive_cross=False, radical_conjugate=False, sign_chart=False):
    """Solve bounded linear, or opt-in rational quadratic, cross-elimination.

    Projective representations can lose nested domain restrictions; verified
    original forward replay is therefore mandatory before claiming any root.
    """
    if type(width) is not int or width not in (24, 30) or type(identity_fast) is not bool:
        raise ValueError("expected width 24 or 30 and boolean identity mode")
    if type(sign_chart) is not bool:
        raise ValueError("expected boolean chart mode")
    if sign_chart:radical=True
    if type(radical_conjugate) is not bool or (radical_conjugate and not radical):
        raise ValueError("conjugate proof requires the opt-in radical path")
    if type(primitive_cross) is not bool or (primitive_cross and not (quadratic or radical or root_choose is not None)):
        raise ValueError("primitive cross requires the opt-in quadratic path")
    if (radical_fast and not radical) or type(radical_fast) is not bool or type(quadratic) is not bool or type(radical) is not bool or (root_choose is not None and not callable(root_choose)):
        raise ValueError("invalid quadratic or root policy options")
    quadratic = quadratic or root_choose is not None or radical
    out = dict(status="refused", reason=None, value=None, paths=[], predicted_routes=[],
               projective=[], cross=None, forward=None, forward_verified=False,
               arithmetic_calls=0, trace=[])
    if identity_fast:out["identity_skips"]=0
    if quadratic:
        out.update(solutions=[], discriminant=None, excluded_domains=0)
    if radical:out.update(radical_solutions=[],radical_arithmetic_calls=0)
    if sign_chart:out["chart"]=dict(original_poles=[],formal_roots=[],radical=False,double=False,complete=False)
    answer_trace_start=None
    tables = backend[0]
    tables.validate()

    def literal(token):
        # Literal encoding only; the parser does not expose user literal 31.
        n = np.fromiter((int(x) for x in format(int(token), f"0{width}b")),
                        dtype=np.uint8, count=width)
        d = np.zeros(width, dtype=np.uint8)
        d[-1] = 1
        return 0, n, d

    zero, one = literal("0"), literal("1")

    def is_zero(reg):
        return not bool(presence(reg[1][None], tables)[0])

    def equal(a, b):
        return a[0] == b[0] and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])

    def alu(op, a, b, stage):
        # All operands are previously admitted canonical learned/literal
        # registers. These identities copy a register, not solve a value.
        # Original forward replay never skips ALU or domain checks.
        if identity_fast and stage[0]!="forward":
            v=None
            if op==0:
                if equal(a,zero):v=b
                elif equal(b,zero):v=a
            elif op==1:
                if equal(a,b):v=zero
                elif equal(b,zero):v=a
            elif op==2:
                if equal(a,zero) or equal(b,zero):v=zero
                elif equal(a,one):v=b
                elif equal(b,one):v=a
            elif op==3 and equal(b,one):
                v=a
            if v is not None:
                out["identity_skips"]+=1
                out["trace"].append(dict(stage=stage,op=op,status="identity",value=v))
                return v
        s = np.asarray([[a[0], b[0]]], dtype=np.uint8)
        n, d = (np.stack((a[j], b[j]))[None] for j in (1, 2))
        inst = np.asarray([[[op, 0, 1]]], dtype=np.int16)
        sig, num, den, code, _, _ = execute(s, n, d, inst, backend, routes)
        out["arithmetic_calls"] += 1
        if code[0] != 1:
            reason = ERR[int(code[0])]
            out["trace"].append(dict(stage=stage, op=op, status=reason, value=None))
            if stage[0] == "forward" and reason == "division_by_zero":
                raise Unsupported("forward_domain")
            raise Unsupported(reason)
        value = (int(sig[0]), num[0].copy(), den[0].copy())
        out["trace"].append(dict(stage=stage, op=op, status="ok", value=value))
        return value

    def evaluate(tree, stage, x=None):
        _, token, left, right = tree
        if left is None:
            if token != "31":
                return literal(token)
            if x is None:
                raise Unsupported("variable_in_constant_subtree")
            return x
        return alu(token, evaluate(left, stage, x), evaluate(right, stage, x), stage)

    def project(node, side_index):
        path, known = [], []
        out["paths"].append(path)
        if node[0] == 0:
            out["predicted_routes"].append([])
            return zero, evaluate(node, ("known", side_index)), zero, one
        while node[2] is not None:
            _, op, lhs, rhs = node
            side = int(bool(rhs[0]))
            node, sibling = (rhs, lhs) if side else (lhs, rhs)
            path.append((op, side))
            known.append(evaluate(sibling, ("known", side_index, len(path)-1)))
        choices = predict_routes(model, path)
        out["predicted_routes"].append(choices)
        if len(choices) != len(path) or any(path[j] not in SOURCE[r] for j,r in enumerate(choices)):
            raise Unsupported("policy_semantic_mismatch")
        # Start x = (1*x+0)/(0*x+1), then follow learned actions bottom-up.
        a,b,c,d = one,zero,zero,one
        for j in range(len(choices)-1,-1,-1):
            r,k = choices[j],known[j]
            stage = ("project", side_index, j)
            mul = lambda u,v: alu(2,u,v,stage)
            if r in (0,1,2):
                kc,kd = mul(k,c),mul(k,d)
                if r == 2:
                    a,b = alu(1,kc,a,stage),alu(1,kd,b,stage)
                else:
                    op = 1 if r == 0 else 0
                    a,b = alu(op,a,kc,stage),alu(op,b,kd,stage)
            elif r == 3:
                if is_zero(k):
                    raise Unsupported("zero_divisor")
                c,d = mul(c,k),mul(d,k)
            elif r == 4:
                a,b = mul(a,k),mul(b,k)
            elif r == 5:
                if sign_chart and not is_zero(a):
                    pole=alu(3,alu(1,zero,b,("source_pole",side_index,j)),a,("source_pole",side_index,j))
                    out["chart"]["original_poles"].append(pole)
                a,b,c,d = mul(k,c),mul(k,d),a,b
            if is_zero(c) and is_zero(d):
                raise Unsupported("identically_zero_denominator")
        return a,b,c,d

    try:
        if (not isinstance(equation, str) or not equation.isascii() or len(equation)>660
                or equation.count("=")!=1):
            raise Unsupported("equation_bound")
        trees = tuple(_tree(build(normal_form(side, variable=True), *syntax, max_len=110))
                      for side in equation.split("="))
        if not any(z[0] for z in trees) or any(z[0]>1 for z in trees):
            raise Unsupported("expected_one_or_two_x_distinct_sides")
        for i,t in enumerate(trees):
            out["projective"].append(project(t,i))
        (a,b,c,d),(e,f,g,h)=out["projective"]
        stage=("cross",)
        mul=lambda u,v:alu(2,u,v,stage)
        plus=lambda u,v:alu(0,u,v,stage)
        sub=lambda u,v:alu(1,u,v,stage)
        q2=sub(mul(a,g),mul(e,c))
        if not quadratic and not is_zero(q2):
            out["cross"]=(q2,None,None)
            raise Unsupported("quadratic_cross_elimination")
        q1=sub(plus(mul(a,h),mul(b,g)),plus(mul(e,d),mul(f,c)))
        q0=sub(mul(b,h),mul(f,d))
        out["cross"]=(q2,q1,q0)
        if quadratic:
            if is_zero(q2) and is_zero(q1):
                if sign_chart:out["chart"]["complete"]=True
                if is_zero(q0):
                    raise Unsupported("indeterminate_identity")
                out.update(status="none",reason="inconsistent_cross_elimination")
                return out
            answer_trace_start=len(out["trace"])
            if is_zero(q2):
                raw=(alu(3,alu(1,zero,q0,("root",)),q1,("root",)),)
            else:
                if primitive_cross:
                    from learned_quadratic_primitive import strip_integer_factor
                    (q2,q1,q0),note=strip_integer_factor((q2,q1,q0),backend,alu)
                    out["primitive_cross"]=note
                stage=("discriminant",)
                ac=alu(2,q2,q0,stage)
                disc=alu(1,alu(2,q1,q1,stage),alu(2,literal("4"),ac,stage),stage)
                out["discriminant"]=disc
                if disc[0]:
                    if sign_chart:out["chart"]["complete"]=True
                    out.update(status="none",reason="negative_discriminant")
                    return out
                from learned_unsigned_root import isqrt_bits
                sqrt=isqrt_bits(np.stack((disc[1],disc[2])),tables,root_choose)
                if not (sqrt["status"]==1).all():
                    raise Unsupported("square_root_refusal")
                if not sqrt["perfect"].all():
                    if not radical:
                        raise Unsupported("nonrational_discriminant")
                    from learned_radical_field import RadicalField
                    field=RadicalField(disc,backend,routes,fast=radical_fast)
                    stage=("radical_coefficients",)
                    den=alu(2,literal("2"),q2,stage)
                    p=alu(3,alu(1,zero,q1,stage),den,stage)
                    q=alu(3,one,den,stage)
                    nq=alu(1,zero,q,stage)

                    replay_divisions=0

                    def replay_field(tree,x):
                        nonlocal replay_divisions
                        _,token,left,right=tree
                        if left is None:
                            return x if token=="31" else field.embed(literal(token))
                        y=field.apply(token,replay_field(left,x),replay_field(right,x))
                        replay_divisions+=int(token==3)
                        return y

                    verified=[]; excluded=0
                    if radical_conjugate and (
                        is_zero(q) or q[0]==nq[0] or
                        not all(np.array_equal(a,b) for a,b in zip(q[1:],nq[1:],strict=True))
                    ):
                        raise Unsupported("radical_conjugate_certificate")
                    try:
                        for x in (((p,q),) if radical_conjugate else ((p,q),(p,nq))):
                            try:
                                lhs,rhs=(replay_field(t,x) for t in trees)
                            except Unsupported as exc:
                                if str(exc)!="division_by_zero":
                                    raise
                                excluded+=1
                                continue
                            if not field.equal(lhs,rhs):
                                raise Unsupported("radical_forward_mismatch")
                            verified.append(x)
                    finally:
                        out["radical_arithmetic_calls"]=field.calls
                        if radical_fast:out["radical_identity_skips"]=field.skips
                        out["arithmetic_calls"]+=field.calls
                    if radical_conjugate and not excluded and len(verified)==1:
                        # Q(sqrt(D)) conjugation fixes every rational literal
                        # and commutes with every operation, including division
                        # by a nonzero value. All original divisions were
                        # checked in the first replay; a nonzero denominator
                        # cannot have zero conjugate.
                        verified.append((p,nq))
                        out["radical_proof"]=dict(kind="exact_conjugation",explicit_roots=1,
                                                   implied_roots=1,checked_divisions=replay_divisions)
                    if excluded or len(verified)!=2:
                        # For the single-occurrence rational envelope each
                        # non-identically-zero denominator has only rational
                        # zeros, so exclusion would violate this certificate.
                        raise Unsupported("unexpected_radical_domain_exclusion")
                    if sign_chart:out["chart"].update(complete=True,radical=True,formal_roots=list(verified))
                    out.update(status="two_irrational",radical_solutions=verified,forward_verified=True)
                    return out
                roots=np.pad(sqrt["root"],((0,0),(width-sqrt["root"].shape[1],0)))
                if not presence(roots[1:2],tables)[0]:
                    raise Unsupported("square_root_zero_denominator")
                rad=(0,roots[0],roots[1])
                stage=("root",)
                minus_b=alu(1,zero,q1,stage)
                den=alu(2,literal("2"),q2,stage)
                if is_zero(rad):
                    raw=(alu(3,minus_b,den,stage),)
                else:
                    raw=(alu(3,alu(0,minus_b,rad,stage),den,stage),
                         alu(3,alu(1,minus_b,rad,stage),den,stage))
            verified=[]
            forward=[]
            excluded=0
            for i,x in enumerate(raw):
                try:
                    lhs=evaluate(trees[0],("forward",0,i),x)
                    rhs=evaluate(trees[1],("forward",1,i),x)
                except Unsupported as exc:
                    if str(exc)!="forward_domain":
                        raise
                    excluded+=1
                    continue
                if not equal(lhs,rhs):
                    raise Unsupported("forward_mismatch")
                verified.append(x)
                forward.append((lhs,rhs))
            if sign_chart:
                out["chart"].update(complete=True,formal_roots=list(raw),
                                    double=not is_zero(q2) and len(raw)==1)
            count=len(verified)
            out.update(status=("none","unique","two")[count],solutions=verified,
                       value=verified[0] if count==1 else None,forward=forward,
                       forward_verified=bool(count),excluded_domains=excluded,
                       reason="all_cross_roots_outside_domain" if count==0 else None)
            return out
        if is_zero(q1):
            raise Unsupported("indeterminate_identity" if is_zero(q0) else "inconsistent_cross_elimination")
        x=alu(3,alu(1,zero,q0,("root",)),q1,("root",))
        lhs=evaluate(trees[0],("forward",0),x)
        rhs=evaluate(trees[1],("forward",1),x)
        out["forward"]=(lhs,rhs)
        if not equal(lhs,rhs):
            raise Unsupported("forward_mismatch")
        out.update(status="unique",value=x,forward_verified=True)
    except Unsupported as exc:
        if answer_trace_start is not None:
            del out["trace"][answer_trace_start:]
        out["reason"]=str(exc)
    return out


def _readable(reg):
    if reg is None:
        return None
    # Decode only after the learned run for human-readable CLI output.
    sign,num,den=reg
    n,d=(int("".join(map(str,x.tolist())),2) for x in (num,den))
    prefix="-" if sign and n else ""
    return f"{prefix}{n}" if d==1 else f"{prefix}{n}/{d}"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("equation")
    p.add_argument("--policy",type=Path,required=True)
    p.add_argument("--stack",type=Path,default=ROOT/"checkpoints")
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--parser-seed",type=int,choices=(7,23,41),default=7)
    p.add_argument("--width",type=int,choices=(24,30),default=24)
    p.add_argument("--identity-fast",action="store_true")
    p.add_argument("--quadratic",action="store_true",
                   help="enable exact rational quadratic roots using the comparator control")
    p.add_argument("--radical-conjugate",action="store_true",help="prove the second root by exact conjugation with --radical")
    p.add_argument("--primitive-cross",action="store_true",help="remove exact integer common factor before the quadratic discriminant")
    p.add_argument("--radical-fast",action="store_true",help="sparse field arithmetic with --radical")
    p.add_argument("--radical",action="store_true",help="enable exact nonrational real radical roots")
    p.add_argument("--root-policy",type=Path,
                   help="enable quadratic roots using explicit learned digit-policy weights")
    a=p.parse_args()
    import torch
    from audit_dmath_integer_router import load_backend
    from portable_optimizer import public_model
    from train_four_op_register import Gate4

    torch.set_num_threads(1)
    model,_=load_policy(a.policy)
    backend=load_backend(a.stack,a.seed)
    ar=Gate4().eval()
    ar.load_state_dict(public_model(a.stack/f"neural-four-op-register-v1-{a.seed}-step380.npz")[0])
    root_choose=None
    if a.root_policy is not None:
        from vm_root_digit_policy import compile_policy, load_policy as load_root_policy
        root_model,_=load_root_policy(a.root_policy)
        table=compile_policy(root_model)
        root_choose=lambda relation:table[relation]
    result=solve(a.equation,parser_for(a.parser_seed),model,backend,ar.compiled(),width=a.width,
                 identity_fast=a.identity_fast,quadratic=a.quadratic,root_choose=root_choose,radical=a.radical,radical_fast=a.radical_fast,primitive_cross=a.primitive_cross,radical_conjugate=a.radical_conjugate)
    result.update(answer=_readable(result["value"]),width=a.width,
                  policy_sha256=sha256(a.policy.read_bytes()).hexdigest(),
                  arithmetic_seed=a.seed,parser_seed=a.parser_seed)
    if "solutions" in result:
        result.update(answers=[_readable(x) for x in result["solutions"]],
                      root_policy_sha256=sha256(a.root_policy.read_bytes()).hexdigest() if a.root_policy else None)
    if result.get("radical_solutions"):
        result["answers"]=[dict(p=_readable(p),q=_readable(q),d=_readable(result["discriminant"]))
                           for p,q in result["radical_solutions"]]
    print(json.dumps(result,default=_json_default,allow_nan=False))


if __name__=="__main__":
    main()

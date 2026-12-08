"""Opt-in raw polynomial equations through the checked learned pointer compiler."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from certified_learned_syntax import build
from discrete_fraction_runtime import presence
from expression_eval import Unsupported
from learned_radical_field import RadicalField
from learned_polynomial_pointer_trace import WidthArithmetic, replay_coefficients, select_trace
from learned_quadratic_primitive import strip_integer_factor
from learned_polynomial_monic import normalize_monic
from learned_polynomial_constant_certificate import constant_receipts,forward_with_constants
from learned_unsigned_root import isqrt_bits
from portable_optimizer import public_model
from train_polynomial_pointer_compiler import Arithmetic, Compiler, SCHEMA, WIDTH, graph, rollout
from vm_math_affine_neural_expression import normal_form


def load_compiler(path):
    """Load the frozen local pointer policy, not its optimizer or another arm."""
    weights,meta=public_model(Path(path))
    if meta.get("schema")!=SCHEMA or meta.get("arm")!="local":
        raise ValueError("expected a frozen local polynomial pointer compiler")
    model=Compiler("local")
    model.load_state_dict(weights,strict=True)
    return model.eval(),meta


def _same(a,b):
    return a[0]==b[0] and all(np.array_equal(x,y) for x,y in zip(a[1:],b[1:],strict=True))


def _register(reg,table,width=WIDTH):
    if (not isinstance(reg,(list,tuple)) or len(reg)!=3 or reg[0] not in (0,1)
            or any(not isinstance(x,np.ndarray) or x.shape!=(width,) or x.dtype.kind not in "biu"
                   or np.any((x!=0)&(x!=1)) for x in reg[1:])):
        raise Unsupported("invalid_compiler_register")
    if not presence(reg[2][None],table)[0] or (reg[0] and not presence(reg[1][None],table)[0]):
        raise Unsupported("invalid_compiler_canonical_sign")
    return reg


def _validate(nodes, compiled, arithmetic, table, width=WIDTH):
    """Independently check emitted node, operand and operation provenance."""
    if compiled["status"]!="ok":
        raise Unsupported(compiled.get("reason") or "compiler_refused")
    live={i:(arithmetic.zero,arithmetic.one,arithmetic.zero) if v==31 else
             (arithmetic.literal(v),arithmetic.zero,arithmetic.zero)
          for i,(op,_,_,v) in enumerate(nodes) if op<0}
    result=[]
    for step in compiled["actions"]:
        i,op,l,r=(step[k] for k in ("node","op","left","right"))
        if (any(type(v) is not int for v in (i,op,l,r)) or not 0<=i<len(nodes) or i in live
                or l not in live or r not in live or (op,l,r)!=nodes[i][:3]):
            raise Unsupported("compiler_action_provenance")
        z=step.get("coefficients")
        if not isinstance(z,(tuple,list)) or len(z)!=3:
            raise Unsupported("missing_compiler_coefficient")
        live[i]=tuple(_register(x,table,width) for x in z)
        result.append((i,op,l,r))
    if len(live)!=len(nodes) or compiled.get("visited_nodes")!=len(nodes):
        raise Unsupported("incomplete_compiler_certificate")
    goal=live[len(nodes)-1]
    claimed=compiled.get("coefficients")
    if not isinstance(claimed,(tuple,list)) or len(claimed)!=3:
        raise Unsupported("missing_compiler_output")
    if not all(_same(x,_register(y,table,width)) for x,y in zip(goal,claimed,strict=True)):
        raise Unsupported("compiler_output_provenance")
    return tuple(result),goal


def _forward(nodes,actions,candidate,literal,apply):
    """Replay the original source with the verified pointers and bound root."""
    values={i:candidate if v==31 else literal(v)
            for i,(op,_,_,v) in enumerate(nodes) if op<0}
    for node,op,left,right in actions:
        values[node]=apply(op,values[left],values[right])
    return values[len(nodes)-1]


def solve_equation(equation,syntax,model,backend,routes,*,width=24,root_choose=None,address_seed=0,
                   trace_only=False,primitive_cross=False,monic_cross=False,cache_constants=False):
    """Solve the bounded polynomial envelope; unsupported inputs refuse atomically.

    The existing pointer compiler stores 24-bit rational coefficients. This
    experiment defaults to width 24. The separate trace replay supports 30.
    Optional coefficient rescaling checks exact reconstruction before use.
    The syntax is explicit binary operations,
    one variable x and bounded nonnegative literals; polynomial division
    requires a proven nonzero constant denominator. There is no host solver.
    """
    if (type(width) is not int or width not in (24,30) or type(address_seed) is not int
            or type(trace_only) is not bool or type(primitive_cross) is not bool or type(monic_cross) is not bool
            or type(cache_constants) is not bool
            or width!=WIDTH and not trace_only):
        raise ValueError("expected bounded width, pointer mode and integer address seed")
    if root_choose is not None and not callable(root_choose):
        raise ValueError("invalid root callback")
    proof=dict(compiler_alu=0,equation_alu=0,forward_alu=0,radical_alu=0,
               pointer_actions=0,verified_roots=0,forward_checks=0)
    out=dict(status="refused",reason=None,value=None,solutions=[],radical_solutions=[],
             coefficients=None,discriminant=None,forward_verified=False,proof=proof)
    mode="syntax"
    if trace_only:
        proof["selected_actions"]=0
    if cache_constants:
        proof.update(constant_receipts=0,cached_forward_nodes=0)
    try:
        if not isinstance(equation,str) or len(equation)>661 or not equation.isascii() or equation.count("=")!=1:
            raise Unsupported("equation_bound")
        sides=equation.split("=")
        texts=[normal_form(side,variable=True) for side in sides]
        trees=[graph(build(text,*syntax,max_len=110)) for text in texts]
        if not any(op<0 and token==31 for nodes in trees for op,_,_,token in nodes):
            raise Unsupported("no_variable")
        mode="compiler"
        arithmetic=WidthArithmetic(backend,routes,width) if trace_only else Arithmetic(backend,routes)
        table=backend[0]
        table.validate()
        candidates=[]
        for i,(nodes,text) in enumerate(zip(trees,texts,strict=True)):
            seed=int.from_bytes(sha256(f"{address_seed}:{i}:{text}".encode()).digest()[:8],"little")
            if trace_only:
                mode="pointer"
                plan=select_trace(model,nodes,seed)
                if plan["status"]!="ok" or plan.get("stop") is not True:
                    raise Unsupported(plan.get("reason") or "missing_learned_stop")
                proof["selected_actions"]+=len(plan["actions"])
                mode="compiler"
                z=replay_coefficients(nodes,plan["actions"],backend,routes,width=width)
            else:
                z=rollout(model,nodes,backend,routes,seed)
            proof["compiler_alu"]+=z.get("alu_calls",0)
            actions,compiled=_validate(nodes,z,arithmetic,table,width)
            proof["pointer_actions"]+=len(actions)
            cached=constant_receipts(nodes,actions,z["actions"],arithmetic) if cache_constants else None
            if cache_constants:
                proof["constant_receipts"]+=len(cached)
            candidates.append((actions,compiled,cached))

        def iszero(z):
            return not bool(presence(z[1][None],table)[0])

        def calc(op,a,b):
            try:
                return arithmetic.dispatch(op,(a,),(b,))[0]
            finally:
                proof["equation_alu"]+=1

        mode="equation"
        try:
            coefficients=arithmetic.dispatch(1,candidates[0][1],candidates[1][1])
        finally:
            proof["equation_alu"]+=3
        c,b,a=coefficients
        zero,one=arithmetic.zero,arithmetic.one
        if iszero(a) and iszero(b):
            out.update(status="identity" if iszero(c) else "none",coefficients=coefficients,
                       reason=None if iszero(c) else "inconsistent_constant")
            return out

        disc=None
        radicals=False
        if iszero(a):
            raw=(calc(3,calc(1,zero,c),b),)
        else:
            normalized_integer=False
            if primitive_cross:
                (a,b,c),receipt=strip_integer_factor((a,b,c),backend,lambda op,u,v,_:calc(op,u,v))
                proof["primitive"]={k:receipt[k] for k in ("status","gcd_calls")}
                normalized_integer=receipt["status"]=="scaled"
                # The original, unscaled coefficients and expression remain
                # available for independent root certification.
            if monic_cross and not normalized_integer:
                # A rejected normalization returns the exact original tape.
                # Never accept a different coefficient unless the original
                # was reconstructed exactly, including all signs/denominators.
                (a,b,c),receipt=normalize_monic((a,b,c),backend,lambda op,u,v,_:calc(op,u,v))
                proof["monic"]=receipt
            square=calc(2,b,b)
            four_ac=calc(2,arithmetic.literal(4),calc(2,a,c))
            disc=calc(1,square,four_ac)
            if disc[0] and not iszero(disc):
                out.update(status="none",reason="negative_discriminant",
                           coefficients=coefficients,discriminant=disc)
                return out
            probe=isqrt_bits(np.stack(disc[1:]),table,root_choose)
            if not (probe["status"]==1).all():
                raise Unsupported("square_root_refusal")
            minus_b=calc(1,zero,b)
            den=calc(2,arithmetic.literal(2),a)
            if probe["perfect"].all():
                bits=probe["root"]
                packed=np.pad(bits,((0,0),(width-bits.shape[1],0)))
                root=_register((0,packed[0],packed[1]),table,width)
                if iszero(root):
                    raw=(calc(3,minus_b,den),)
                else:
                    raw=(calc(3,calc(0,minus_b,root),den),calc(3,calc(1,minus_b,root),den))
                    if _same(*raw):
                        raise Unsupported("unexpected_duplicate_rational_root")
            else:
                radicals=True
                p=calc(3,minus_b,den)
                q=calc(3,one,den)
                nq=calc(1,zero,q)
                if iszero(q) or q[0]==nq[0] or not all(np.array_equal(x,y) for x,y in zip(q[1:],nq[1:],strict=True)):
                    raise Unsupported("invalid_radical_conjugates")
                raw=((p,q),(p,nq))

        mode="forward"
        field=None
        if radicals:
            field=RadicalField(disc,backend,routes,fast=True)
            proof["radical_alu"]=field.calls
            enter=lambda token:field.embed(arithmetic.literal(token))
            equal=field.equal
            def apply(op,u,v):
                old=field.calls
                try:
                    return field.apply(op,u,v)
                finally:
                    spent=field.calls-old
                    proof["forward_alu"]+=spent
                    proof["radical_alu"]+=spent
        else:
            enter=arithmetic.literal
            equal=_same
            def apply(op,u,v):
                old=arithmetic.calls
                try:
                    return arithmetic.dispatch(op,(u,),(v,))[0]
                finally:
                    proof["forward_alu"]+=arithmetic.calls-old

        def replay_side(i,x):
            nodes=trees[i]
            actions,_,receipts=candidates[i]
            if receipts:
                value,skipped=forward_with_constants(nodes,actions,x,enter,apply,receipts,
                                                     field.embed if radicals else lambda k:k)
                proof["cached_forward_nodes"]+=skipped
                return value
            return _forward(nodes,actions,x,enter,apply)

        for x in raw:
            lhs=replay_side(0,x)
            rhs=replay_side(1,x)
            proof["forward_checks"]+=1
            if not equal(lhs,rhs):
                raise Unsupported("forward_mismatch")
        proof["verified_roots"]=len(raw)
        out.update(status="two_irrational" if radicals else "unique" if len(raw)==1 else "two",
                   value=raw[0] if len(raw)==1 else None,
                   coefficients=coefficients,discriminant=disc,forward_verified=True,
                   solutions=[] if radicals else list(raw),radical_solutions=list(raw) if radicals else [])
    except (Unsupported,ValueError) as exc:
        out["reason"]=str(exc)
        out["failure_stage"]=mode
    return out


solve=solve_equation

"""Optional one-variable expression inversion with certified learned syntax and ALU."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from certified_learned_syntax import build
from discrete_fraction_runtime import presence
from expression_eval import Unsupported
from four_op_register_runtime import execute
from learned_gauss_three import ERR
from vm_inverse_policy import load_policy, predict_routes
from vm_math_affine_neural_expression import OPS, normal_form, parser_for

# Wiring for the six neural policy outputs, not an op/side-to-route answer key.
# Entries name one learned ALU operation and whether to reverse y, k.
WIRE = ((0, False), (1, False), (1, True), (2, False), (3, False), (3, True))
ROOT = Path(__file__).resolve().parent


def _tree(program):
    stack = []
    for tag, token in program:
        if tag == "number":
            stack.append((int(token == "31"), token, None, None))
        elif tag == "binary" and token in OPS and len(stack) >= 2:
            right, left = stack.pop(), stack.pop()
            stack.append((left[0] + right[0], OPS[token], left, right))
        else:
            raise Unsupported("malformed_instructions")
    if len(stack) != 1:
        raise Unsupported("malformed_instructions")
    return stack[0]


def solve(equation, syntax, model, backend, routes, *, width=24, verify=True):
    """Solve one bounded equation with exactly one explicit x, on either side.

    Shape and domain checks are deterministic guards. Only the learned policy
    chooses inverse instructions. The host never evaluates scalar rational
    expressions or consults a symbolic inverse table.
    """
    if type(width) is not int or width not in (24, 30) or type(verify) is not bool:
        raise ValueError("expected width 24 or 30 and boolean verify")
    out = dict(status="refused", reason=None, value=None, path=[], predicted_routes=[],
               trace=[], forward_verified=False, arithmetic_calls=0)
    tables = backend[0]
    tables.validate()
    one = np.zeros(width, dtype=np.uint8)
    one[-1] = 1

    def is_zero(reg):
        return not bool(presence(reg[1][None], tables)[0])

    def literal(token):
        if token == "31":
            raise Unsupported("variable_replay")
        bits = np.fromiter((int(bit) for bit in format(int(token), f"0{width}b")),
                           dtype=np.uint8, count=width)
        return (0, bits, one.copy())

    def alu(op, lhs, rhs, stage):
        sig = np.asarray([[lhs[0], rhs[0]]], dtype=np.uint8)
        num, den = (np.stack([lhs[j], rhs[j]])[None] for j in (1, 2))
        inst = np.asarray([[[op, 0, 1]]], dtype=np.int16)
        s, n, d, status, _, _ = execute(sig, num, den, inst, backend, routes)
        out["arithmetic_calls"] += 1
        if status[0] != 1:
            out["trace"].append(dict(stage=stage, op=op, status=ERR[int(status[0])], value=None))
            raise Unsupported(ERR[int(status[0])])
        value = (int(s[0]), n[0].copy(), d[0].copy())
        out["trace"].append(dict(stage=stage, op=op, status="ok", value=value))
        return value

    def known(tree):
        count, token, left, right = tree
        if count:
            raise Unsupported("variable_in_known_subtree")
        return literal(token) if left is None else alu(token, known(left), known(right), "known")

    try:
        if (not isinstance(equation, str) or not equation.isascii() or len(equation) > 660
                or equation.count("=") != 1):
            raise Unsupported("equation_bound")
        trees = tuple(_tree(build(normal_form(side, variable=True), *syntax, max_len=110))
                      for side in equation.split("="))
        if sum(z[0] for z in trees) != 1:
            raise Unsupported("expected_exactly_one_x")
        variable_side = int(bool(trees[1][0]))
        out["variable_side"] = variable_side
        node = trees[variable_side]
        target = known(trees[1-variable_side])
        path = out["path"]
        constants = []
        while node[2] is not None:
            _, op, lhs, rhs = node
            side = int(bool(rhs[0]))
            node, sibling = (rhs, lhs) if side else (lhs, rhs)
            path.append((op, side))
            constants.append(known(sibling))
        if node[1] != "31":
            raise Unsupported("variable_replay")
        decisions = out["predicted_routes"] = predict_routes(model, path)
        y = target
        for j, ((op, side), k, route) in enumerate(zip(path, constants, decisions, strict=True)):
            if op == 2 and is_zero(k):
                raise Unsupported("nonunique_zero_multiplier" if is_zero(y) else "inconsistent_zero_multiplier")
            if op == 3 and side == 0 and is_zero(k):
                raise Unsupported("zero_divisor")
            if op == 3 and side == 1:
                if is_zero(k):
                    raise Unsupported("nonunique_zero_numerator" if is_zero(y) else "inconsistent_zero_numerator")
                if is_zero(y):
                    raise Unsupported("inconsistent_nonzero_over_variable")
            inv, swap = WIRE[route]
            y = alu(inv, k if swap else y, y if swap else k, ("inverse", j))
        answer = y
        if verify:
            for j in range(len(path)-1, -1, -1):
                op, side = path[j]
                k = constants[j]
                y = alu(op, k if side else y, y if side else k, ("forward", j))
            if not (
                    y[0] == target[0] and np.array_equal(y[1], target[1]) and np.array_equal(y[2], target[2])):
                raise Unsupported("forward_mismatch")
            out["forward_verified"] = True
        out.update(status="unique" if verify else "candidate", value=answer)
    except Unsupported as err:
        out["reason"] = str(err)
    return out


def format_value(value):
    """Display a decoded register without doing arithmetic on the equation."""
    if value is None:
        return None
    sign, numerator, denominator = value
    n,d = (int("".join(map(str, bits)),2) for bits in (numerator,denominator))
    return ("-" if sign else "") + str(n) + ("/"+str(d) if d!=1 else "")


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj).__name__)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("equation")
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--stack", type=Path, default=ROOT/"checkpoints")
    p.add_argument("--seed", type=int, choices=(37, 83), default=37)
    p.add_argument("--parser-seed", type=int, choices=(7, 23, 41), default=7)
    p.add_argument("--width", type=int, choices=(24, 30), default=24)
    a = p.parse_args()

    import torch
    from audit_dmath_integer_router import load_backend
    from portable_optimizer import public_model
    from train_four_op_register import Gate4

    torch.set_num_threads(1)
    net, _ = load_policy(a.policy)
    b = load_backend(a.stack, a.seed)
    ar = Gate4().eval()
    ar.load_state_dict(public_model(a.stack/f"neural-four-op-register-v1-{a.seed}-step380.npz")[0])
    result = solve(a.equation, parser_for(a.parser_seed), net, b, ar.compiled(), width=a.width)
    result.update(answer=format_value(result["value"]), width=a.width, policy_sha256=sha256(a.policy.read_bytes()).hexdigest(),
                  arithmetic_seed=a.seed, parser_seed=a.parser_seed)
    print(json.dumps(result, default=_json_default, allow_nan=False))


if __name__ == "__main__":
    main()

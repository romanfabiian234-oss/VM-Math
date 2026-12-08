"""Map bounded ASCII infix equations through the existing certified learned parser."""
import re

import numpy as np

from affine_equation_runtime import solve_graphs
from certified_learned_syntax import build
from expression_eval import Unsupported

LEX = re.compile(r"[0-9]+|x|[()+*/-]|[ \t\r\n]+", re.ASCII)
OPS = {"+": 0, "-": 1, "*": 2, "/": 3}


def compile_side(text, syntax, *, width=16):
    """Encode leaf payloads separately; learned scope and ranking pick operators."""
    if not isinstance(text, str) or not text.isascii() or not 0 < len(text) <= 330:
        raise Unsupported("input_bound")
    if type(width) is not int or not 1 <= width <= 30:
        raise ValueError("invalid literal width")
    tokens = LEX.findall(text)
    if "".join(tokens) != text:
        raise Unsupported("token")
    expect = True
    depth = 0
    leaf = []
    mapped = []
    for item in tokens:
        if item.isspace():
            continue
        if item == "x" or item.isdecimal():
            if not expect:
                raise Unsupported("adjacent_atom")
            if len(leaf) >= 31:
                raise Unsupported("leaf_bound")
            if item == "x":
                q = None
            else:
                if len(item) > 10 or (len(item) > 1 and item[0] == "0"):
                    raise Unsupported("literal")
                q = int(item)
                if q.bit_length() > width:
                    raise Unsupported("literal_bound")
            mapped.append(str(len(leaf)))
            leaf.append(q)
            expect = False
        elif item == "(":
            if not expect:
                raise Unsupported("implicit_multiply")
            depth += 1
            if depth > 18:
                raise Unsupported("nesting_bound")
            mapped.append(item)
        elif item == ")":
            if expect or depth == 0:
                raise Unsupported("close")
            depth -= 1
            mapped.append(item)
        else:
            if expect:
                raise Unsupported("unary_or_missing_atom")
            mapped.append(item)
            expect = True
    if expect or depth:
        raise Unsupported("incomplete")
    code = build("".join(mapped), *syntax)
    stack = []
    nodes = []
    order = []
    for tag, value in code:
        if tag == "number" and 0 <= (ix := int(value)) < len(leaf):
            stack.append(ix)
            order.append(ix)
        elif tag == "binary" and value in OPS and len(stack) >= 2:
            rhs, lhs = stack.pop(), stack.pop()
            stack.append(len(leaf) + len(nodes))
            nodes.append((OPS[value], lhs, rhs))
        else:
            raise Unsupported("invalid_learned_program")
    if len(stack) != 1 or order != list(range(len(leaf))) or (not nodes and len(leaf) != 1):
        raise Unsupported("incomplete_learned_program")
    shifts = np.arange(width - 1, -1, -1)
    tags = np.asarray([q is None for q in leaf], dtype=np.uint8)
    mag = np.asarray([q or 0 for q in leaf], dtype=np.int64)
    numerators = ((mag[:, None] >> shifts) & 1).astype(np.uint8)
    denominators = np.zeros_like(numerators)
    denominators[:, -1] = 1
    return (tags, np.zeros(len(leaf), dtype=np.uint8), numerators, denominators, tuple(nodes)), tuple(code)


def solve_infix(equation, syntax, backend, arithmetic, affine_routes, selector, terminal, *, width=16):
    if not isinstance(equation, str) or not 0 < len(equation) <= 661 or equation.count("=") != 1:
        return dict(stage="format", status="equation_bound", programs=(), result=None)
    graphs = []
    programs = []
    for side, text in zip(("left", "right"), equation.split("=")):
        try:
            graph, code = compile_side(text, syntax, width=width)
        except Unsupported as e:
            return dict(stage=side, status=str(e), programs=tuple(programs), result=None)
        graphs.append(graph)
        programs.append(code)
    result = solve_graphs(*graphs, backend, arithmetic, affine_routes, selector, terminal)
    return dict(stage=result["stage"], status=result["status"], programs=tuple(programs), result=result)

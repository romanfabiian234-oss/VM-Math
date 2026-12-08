"""Opt-in composition of two certified affine DAG traces and a learned equation route."""
import numpy as np

from affine_tree_runtime import run_tree
from linear_route_runtime import solve

# solve expects addressed terms tagged as (side, coefficient-versus-constant).
TAGS = np.asarray([[[0, 0], [0, 1], [1, 0], [1, 1]]], dtype=np.uint8)


def solve_graphs(left, right, backend, arithmetic, affine_routes, selector, terminal):
    """Take (tags, signs, numerators, denominators, nodes) for each equation side.

    No cross-side cancellation is attempted before both sides are certified.
    The caller sees the first failing side or both graph traces plus the
    terminal's residuals, selected indexes, classification and solution.
    """
    certificates = []
    for name, graph in (("left", left), ("right", right)):
        result = run_tree(*graph, backend, arithmetic, affine_routes)
        certificates.append(result)
        if result["status"] != "ok":
            return dict(stage=name, status=result["status"], graphs=tuple(certificates), solved=None)
    v = [r["value"] for r in certificates]
    if v[0][1].shape[1] != v[1][1].shape[1]:
        raise ValueError("equation sides must have matching bit widths")
    states = tuple(np.concatenate(k, axis=0)[None] for k in zip(*v))
    solved = solve(TAGS, *states, selector, terminal, backend, arithmetic)
    return dict(stage="terminal", status=int(solved[0][0]), graphs=tuple(certificates), solved=solved)

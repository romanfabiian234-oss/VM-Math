from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch
import unittest

from affine_equation_runtime import solve_graphs
from audit_dmath_integer_router import load_backend
from portable_optimizer import public_model
from train_affine_tree_gate import AffineGate, as_values, encoding
from train_four_op_register import Gate4
from train_linear_route import LinearRoute

STACK = Path(__file__).resolve().parents[1] / "checkpoints"


class AffineEquationTest(unittest.TestCase):
    def test_two_branches_and_no_cross_side_cancellation_of_nonlinearity(self):
        models = [AffineGate().eval(), Gate4().eval(), LinearRoute().eval()]
        for m, name in zip(models, ("neural-affine-tree-gate-v1-37-step410", "neural-four-op-register-v1-37-step380", "neural-linear-route-v2-37-step400")):
            m.load_state_dict(public_model(STACK / (name + ".npz"))[0])
        gate, ar, eq = models
        backend = load_backend(STACK, 37)
        left = encoding(((None, F(2)), ((0, 0, 1), (2, 2, 1))))  # 2(x+2)
        right = encoding(((None, F(1)), ((0, 0, 1),)))           # x+1
        square = encoding(((None,), ((2, 0, 0),)))
        def run(l, r):
            return solve_graphs(l, r, backend, ar.compiled(), gate.compiled(), *eq.compiled())
        with patch("train_affine_tree_gate.reference", side_effect=AssertionError("offline only")):
            got = run(left, right)
            ident = run(left, left)
            rejected = run(square, square)
        self.assertEqual(got["status"], 0)
        self.assertEqual(as_values(got["solved"][1:4]), (-3,))
        self.assertEqual(ident["status"], 2)
        self.assertEqual((rejected["stage"], rejected["status"]), ("left", "nonlinear_product"))

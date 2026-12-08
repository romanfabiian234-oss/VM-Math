from pathlib import Path
from unittest.mock import patch
import unittest

from audit_dmath_integer_router import load_backend
from affine_tree_runtime import run_tree
from portable_optimizer import public_model
from train_affine_tree_gate import AffineGate, as_values, data, encoding
from train_four_op_register import Gate4

STACK = Path(__file__).resolve().parents[1] / "checkpoints"


class AffineTreeRuntimeTest(unittest.TestCase):
    def test_runs_learned_gate_without_offline_reference(self):
        route = AffineGate().eval()
        route.load_state_dict(public_model(STACK / "neural-affine-tree-gate-v1-37-step410.npz")[0])
        math = Gate4().eval()
        math.load_state_dict(public_model(STACK / "neural-four-op-register-v1-37-step380.npz")[0])
        b = load_backend(STACK, 37)
        cases = data()["crafted"]
        with patch("train_affine_tree_gate.reference", side_effect=AssertionError("offline only")):
            got = [run_tree(*encoding(row), b, math.compiled(), route.compiled()) for row in cases]
        statuses = [r["status"] for r in got]
        self.assertEqual(statuses.count("ok"), 2)
        self.assertIn("variable_divisor", statuses)
        self.assertIn("nonlinear_product", statuses)
        self.assertEqual(as_values(got[2]["records"][1][1]), (0, 0))
        self.assertEqual(as_values(got[2]["value"]), (0, 2))

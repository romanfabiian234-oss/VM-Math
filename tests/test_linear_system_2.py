import unittest
from fractions import Fraction as Q

from composed_linear import compile_premises
from expression_eval import Unsupported
from linear_system_2 import solve_system


class LinearSystemTests(unittest.TestCase):
    def test_row_permutation_and_rescaling_preserve_solution(self):
        expected={"u":Q(1,3),"v":Q(2,3)}
        self.assertEqual(solve_system("u+v = 1, u-v = -1/3",{},None),expected)
        self.assertEqual(solve_system("9*u-9*v = -3, 7*u+7*v = 7",{},None),expected)

    def test_formula_is_supported_only_for_full_rank_and_affine(self):
        for q in ("u+v = 7, u+v = 5","u+v = 7, 2*u+2*v = 14",
                  "u*v = 0, u+v = 1","u/v = 2, v = 1","u+v = 3, v = 2, u=1",
                  "u+v = 3, v+w = 2"):
            with self.subTest(q=q), self.assertRaises(Unsupported):
                solve_system(q,{},None)
        with self.assertRaises(Unsupported):
            solve_system("u+v = 3, v = 2",{},"v")

    def test_prior_binding_and_output_certificate(self):
        q="Let a = 8. Suppose 2*u+v = a, u-v = 1. Solve u*x = v+1 for x."
        out,certificate=compile_premises(q,system_solver=solve_system)
        self.assertEqual(out,1)
        self.assertEqual([(p["symbol"],p["value"]) for p in certificate],[("a","8"),("u","3"),("v","2")])
        with self.assertRaises(Unsupported):
            compile_premises(q)

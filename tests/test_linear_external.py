from fractions import Fraction
import unittest

from expression_eval import Unsupported
from linear_external import boundary, solve


class VerifiedLinearTests(unittest.TestCase):
    def test_cancellation_and_large_integer_solution(self):
        self.assertEqual(solve("Solve 2*(x-0.1) = 1/3 + x for x."),Fraction(8,15))
        self.assertEqual(solve("Solve 9876543210987654321 + 4*d = 9876543210987654329 for d."),2)
        self.assertEqual(solve("Solve 2*(x-0.1)+62 = 1/3 + x + 62 for x."),Fraction(8,15))

    def test_linear_control_agrees_exactly(self):
        try:
            import sympy
        except ImportError:
            self.skipTest("optional SymPy control")
        for q in ("Solve r/7 = 2/17 for r.","Solve -4*a + 1 = a/2 - 3 for a."):
            self.assertEqual(solve(q,"sympy"),solve(q,"rational"))

    def test_declines_nonunique_invalid_and_wrong_envelope(self):
        got=boundary()
        self.assertEqual(got,{"expected_refusal":7})
        with self.assertRaises(Unsupported):
            solve("Solve x**2 + 3 = 8 for x.")

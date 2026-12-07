from fractions import Fraction
import unittest

from composed_linear import audit, compile_premises
from expression_eval import Unsupported


class PremisesTests(unittest.TestCase):
    def test_explicit_bindings_preserve_order_and_fraction(self):
        q="Let a be 3/4. Suppose 2*b = 1-a. Let c = b+a. Solve 2*x = c for x."
        x,proof=compile_premises(q)
        self.assertEqual(x,Fraction(7,16))
        self.assertEqual([(p["symbol"],p["value"]) for p in proof],[("a","3/4"),("b","1/8"),("c","7/8")])
        with self.assertRaises(Unsupported):
            compile_premises(q,"let_only")

    def test_documentary_boundary_panel(self):
        self.assertEqual(audit(),{"match":14})

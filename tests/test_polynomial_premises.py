from fractions import Fraction as Q
import unittest
from polynomial_scope import solve,Unsupported

class PremiseAblationTest(unittest.TestCase):
    def test_scalar_and_unique_system(self):
        a="Suppose 2*k = 6. Solve x**2 - k*x = 0."
        b="Suppose a+b=5, a-b=1. Solve x**2 - a*x + b = 0."
        self.assertEqual(solve(a,1)[1],((Q(0),1),(Q(3),1)))
        with self.assertRaises(Unsupported):
            solve(a,0)
        with self.assertRaises(Unsupported):
            solve(b,1)
        self.assertEqual(solve(b,2)[1],((Q(1),1),(Q(2),1)))

    def test_refuse_ambiguous_and_goal_bound(self):
        for q in ("Suppose a+b=5, 2*a+2*b=10. Solve x-a=0.",
                  "Suppose k=k. Solve y-k=0.",
                  "Suppose x=2. Solve x**2=4."):
            with self.subTest(q=q),self.assertRaises(Unsupported):
                solve(q,2)

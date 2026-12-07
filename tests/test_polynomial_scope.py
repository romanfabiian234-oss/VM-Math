from fractions import Fraction as Q
import unittest
from polynomial_scope import solve,Unsupported

class PolynomialScopeTest(unittest.TestCase):
    def test_derivative_closure_and_last_equation(self):
        q="Let f(x) be the second derivative of x**4/12 - x**2/2. Let f(y) = 0. What is y?"
        self.assertEqual(solve(q)[1],((Q(-1),1),(Q(1),1)))

    def test_scalar_and_function_bindings_for_factor(self):
        q="Let p(t) = t**2-1. Let n be p(2). Factor x**2-3*x+n-3."
        s,cert,v,p=solve(q)
        self.assertEqual((s,cert,v),(Q(1),((Q(0),1),(Q(3),1)),"x"))

    def test_never_discard_unknown_or_accept_recursion(self):
        for q in ("Unexpected constraint. Solve x = 0.",
                  "Let f(x) = f(x). Solve f(y) = 0.",
                  "Let z be 1. Let z be 2. Solve x = z."):
            with self.subTest(q=q),self.assertRaises(Unsupported):
                solve(q)

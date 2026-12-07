from fractions import Fraction as Q
import unittest
from polynomial_verified import envelope, add, convert, rational_roots, Unsupported

def solve(q):
    a,b=envelope(q)
    return rational_roots(add(convert(a),convert(b),-1))

class PolynomialProofTest(unittest.TestCase):
    def test_duplicate_zero_and_rational_roots(self):
        self.assertEqual(solve("Solve (x - 1/3)**2 * x * (x + 4) = 0 for x."),[Q(-4),Q(0),Q(1,3)])

    def test_reject_irreducible_remainder_rational_function_and_wrong_variable(self):
        for q in ("Solve x*(x**2-2)=0.","Solve x/x=1.","Solve x**2=1 for y."):
            with self.subTest(q=q), self.assertRaises(Unsupported):
                solve(q)

    def test_nonzero_rhs(self):
        self.assertEqual(solve("What is x in x**2 = 4?"),[Q(-2),Q(2)])

from fractions import Fraction as Q
import unittest
from quadratic_surds import quadratic,Unsupported

class UnreducedSurdTest(unittest.TestCase):
    def test_huge_nonsquare_and_square_proofs(self):
        q="Solve x**2 = 3000007."
        with self.assertRaisesRegex(Unsupported,"radical_reduction_budget"):
            quadratic(q)
        self.assertEqual(quadratic(q,True),("conjugate",(Q(0),Q(1,2),Q(12000028))))
        self.assertEqual(quadratic("Solve x**2 = 4000000.",True),
                         ("rational",((Q(-2000),1),(Q(2000),1))))

from fractions import Fraction as Q
import unittest
from quadratic_surds import quadratic,separate_square,Unsupported

class QuadraticSurdTest(unittest.TestCase):
    def test_reduced_surd_and_negative_leading_term(self):
        self.assertEqual(quadratic("Solve -2*(x-1/3)**2 = -24."),
                         ("conjugate",(Q(1,3),Q(2),3)))
        self.assertEqual(separate_square(Q(12,25)),(Q(2,5),3))

    def test_no_real_root_distinct_from_decline(self):
        self.assertEqual(quadratic("Solve x**2+1=0."),("no_real",()))
        with self.assertRaises(Unsupported):
            quadratic("Solve x**3+1=0.")

    def test_double_root(self):
        self.assertEqual(quadratic("Solve 9*(x-1/3)**2 = 0."),
                         ("rational",((Q(1,3),2),)))

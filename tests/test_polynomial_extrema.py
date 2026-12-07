from fractions import Fraction as Q
import unittest
from polynomial_extrema import extrema,check_extrema


class PolyExtrema(unittest.TestCase):
    def test_tight_result_nonzero_width_at_irrational_critical_value(self):
        p=(0,-2,0,1)
        z=extrema(p,0,2)
        self.assertLess(z.minimum[0],z.minimum[1])
        self.assertLess(z.minimum[1]-z.minimum[0],Q(1,10**7))
        self.assertEqual(z.maximum,(Q(4),Q(4)))
        self.assertTrue(check_extrema(p,0,2,z))

    def test_endpoint_critical_only_and_constant(self):
        self.assertEqual(extrema((0,0,1),0,1).minimum,(0,0))
        self.assertEqual(extrema((5,),-6,1).maximum,(5,5))

    def test_stationary_range_proof_requires_stationary_witness(self):
        p=(0,-2,0,1)
        z=extrema(p,0,2,form="stationary")
        self.assertTrue(check_extrema(p,0,2,z,form="stationary"))
        from dataclasses import replace
        self.assertFalse(check_extrema(p,0,2,replace(z,critical=((Q(1,4),Q(1,2)),)),
                                      form="stationary"))

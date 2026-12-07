import unittest
from fractions import Fraction as Q
from noisy_variance import bound_variance,moments_bound


class VarianceBoundTest(unittest.TestCase):
    def test_interior_maximum_despite_zero_endpoint_variance(self):
        v=moments_bound(((0,0),(10,0)))
        self.assertEqual((v.low,v.high,v.witness),(Q(0),Q(25),(0,1,Q(1,2))))

    def test_mechanism_zero_evidence_excluded_without_inventing_moment(self):
        e=((1,10,Q(1,2)),)
        v=bound_variance(e,({0:Q(1)},{1:Q(1)},{2:Q(1)}))
        self.assertEqual((v.status,v.low,v.high),('range',Q(0),Q(25)))

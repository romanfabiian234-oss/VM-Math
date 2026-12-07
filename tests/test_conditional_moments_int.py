import unittest
from fractions import Fraction as Q
from conditional_moments_int import condition_int
from conditional_moments_probe import independent,panel


class ConditionalIntTest(unittest.TestCase):
    def test_fraction_density_and_signed(self):
        for data,obs,base in panel(518185,'ordinary',65):
            got=condition_int(data,obs,base=base)
            self.assertEqual((got.evidence,got.mean,got.variance),independent(data,obs,base))

    def test_huge_denominator_bound(self):
        result=condition_int(((1,1,Q(1,43)),)*128,64,max_bits=32)
        self.assertEqual((result.status,result.evidence),('unresolved',None))

    def test_fixed_and_zero_probability(self):
        result=condition_int(((2,3,Q(1)),(5,9,Q(0))),2)
        self.assertEqual((result.status,result.mean,result.variance),('exact',Q(3),Q(0)))

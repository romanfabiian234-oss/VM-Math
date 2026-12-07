from fractions import Fraction as Q
import unittest
from optimal_value import test_value
from rational_sign import multiply


class BoundProof(unittest.TestCase):
    def test_exact_minimum_at_irrational_point(self):
        self.assertEqual(test_value((4,0,-4,0,1),(1,),-3,3,0).attainment,"attained")
        self.assertEqual(test_value((4,0,-4,0,1),(1,),-3,3,Q(-1,10)).status,"not_optimal")

    def test_missing_point_gives_infimum_not_minimum(self):
        n=multiply((0,0,1),(0,1))
        self.assertEqual(test_value(n,(0,1),-2,2,0).attainment,"unattained")

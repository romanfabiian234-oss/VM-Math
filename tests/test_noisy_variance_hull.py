import unittest
from fractions import Fraction as Q
from noisy_variance_hull import hull_bound


class VarianceHullTest(unittest.TestCase):
    def test_duplicate_mean_only_helps_upper_envelope(self):
        v=hull_bound(((0,0),(0,1),(10,0)))
        self.assertEqual((v.low,v.high),(Q(0),Q(10201,400)))

    def test_equal_means_stop_at_largest_variance(self):
        v=hull_bound(((2,3),(2,15),(2,12)))
        self.assertEqual((v.low,v.high),(Q(3),Q(15)))

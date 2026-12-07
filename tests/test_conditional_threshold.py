import unittest
from fractions import Fraction as Q

from conditional_threshold import chance
from conditional_threshold_probe import enumerate_tail


class ConditionalThresholdTest(unittest.TestCase):
    def test_uniform_given_two_options(self):
        e=((1,4,Q(1,2)),(1,9,Q(1,2)))
        got=chance(e,1,5)
        self.assertEqual((got.evidence,got.tail),(Q(1,2),Q(1,2)))

    def test_negative_future_contribution_can_unset_predicate(self):
        e=((1,13,Q(2,3)),(1,-12,Q(1,3)),(-1,-15,Q(1,2)))
        for q in range(-1,3):
            for t in range(-18,20,3):
                got=chance(e,q,t)
                self.assertEqual((got.evidence,got.tail),enumerate_tail(e,q,t,0))

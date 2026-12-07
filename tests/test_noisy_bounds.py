import unittest
from fractions import Fraction as Q
from noisy_bounds import bound_means


class NoisyBoundsTest(unittest.TestCase):
    def test_bounds_tight_and_zero_evidence_not_a_mean(self):
        e=((1,8,Q(1,2)),)
        a=bound_means(e,({0:Q(1)},{1:Q(1)},{2:Q(1)}))
        self.assertEqual((a.min_probability,a.max_probability,a.min_mean,a.max_mean,a.usable_models),
                         (Q(0),Q(1,2),Q(0),Q(8),2))

    def test_no_alternative_a_precise_answer_for_certified_order(self):
        a=bound_means(((1,7,Q(1,2)),),({1:Q(1)},{1:Q(1,3)}))
        self.assertEqual((a.status,a.min_mean,a.max_mean),('proved',Q(7),Q(7)))

    def test_separate_laws_can_work_when_union_reaches_limit(self):
        a=bound_means(((1,1,Q(1,2)),)*8,({0:Q(1)},{8:Q(1)}),limit=1)
        self.assertEqual((a.status,a.min_mean,a.max_mean),('range',Q(0),Q(8)))

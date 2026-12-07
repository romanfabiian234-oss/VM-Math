import unittest
from fractions import Fraction as Q

from conditional_moments import condition
from conditional_moments_probe import independent,panel


class ConditionalMomentTest(unittest.TestCase):
    def test_full_exact_reference(self):
        for mode in ('ordinary','impossible'):
            for data,obs,base in panel(931751,mode,55):
                got=condition(data,obs,base=base)
                self.assertEqual((got.evidence,got.mean,got.variance),independent(data,obs,base))

    def test_conditional_weights_are_not_flat(self):
        x=condition(((1,10,Q(3,4)),(1,20,Q(1,4))),1)
        self.assertEqual((x.evidence,x.mean,x.variance),(Q(5,8),Q(11),Q(9)))

    def test_impossible_or_capped_never_fakes_a_probability(self):
        self.assertIsNone(condition(((2,4,Q(1,2)),),1).mean)
        self.assertIsNone(condition(((1,3,Q(1,2)),)*100,47,limit=1).evidence)

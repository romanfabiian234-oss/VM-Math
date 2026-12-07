import unittest
from fractions import Fraction as Q
from swap_probability import conditional,distribution
from swap_probability_probe import inputs,oracle


class SwapProbabilityTest(unittest.TestCase):
    def test_joint_probability_and_reverse_crosscheck(self):
        for mode in ('random','disjoint','coupled'):
            for n,ops,q in inputs(411561,mode,48):
                self.assertEqual(distribution(n,ops,q).masses,oracle(n,ops,q))

    def test_information_about_one_slot_changes_the_other(self):
        a=distribution(3,((0,1,Q(2,3)),),(0,1))
        self.assertEqual(conditional(a,1,1),('exact',Q(1,3),{(0,1):Q(1)}))
        self.assertEqual(conditional(a,1,2),('impossible',Q(0),{}))

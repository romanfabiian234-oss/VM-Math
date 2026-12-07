import unittest
from fractions import Fraction as Q
from swap_repeat import repeats


class RepeatedSwapTest(unittest.TestCase):
    def test_probability_redrawn_every_round_and_bit_bound(self):
        block=((0,1,Q(1,3)),)
        self.assertEqual(repeats(2,block,0,2).masses,{(0,):Q(5,9),(1,):Q(4,9)})
        self.assertEqual(repeats(2,block,0,1000,bit_cap=50).status,'unresolved')

    def test_identity_prior_when_no_loop_executes(self):
        self.assertEqual(repeats(4,((0,1,Q(1,3)),),0,0).masses,{(0,):Q(1)})

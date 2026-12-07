import unittest
from fractions import Fraction as Q
from swap_flag_prob import Flag,infer
from swap_flag_prob_probe import cases,forward


class CommonFlagProbabilityTest(unittest.TestCase):
    def test_forward_verification(self):
        for mode in ('shared','opposite','mixed'):
            for n,ops,q,p in cases(983511,mode,42):
                self.assertEqual(infer(n,ops,q,p).masses,forward(n,ops,q,p))

    def test_irrelevant_first_in_reverse_defers_the_decision(self):
        e=((0,1,Flag('x')),(2,3,Flag('x')))
        self.assertEqual(infer(4,e,(0,),{'x':Q(1,3)}).masses,{(0,):Q(2,3),(1,):Q(1,3)})

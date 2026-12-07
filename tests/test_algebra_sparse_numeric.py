import unittest
from fractions import Fraction as Q
from algebra_support import Case,local_proof
from algebra_sparse_numeric import minimum_norm


class NumericSupport(unittest.TestCase):
    def test_float_ill_conditioned_proposal_never_certifies(self):
        tiny=Q(1,2**61)
        c=Case(2,(({0:1,1:1},5),({0:1,1:1+tiny},5+tiny*2)),{0:1},(0,1))
        self.assertEqual(local_proof(c,minimum_norm(c,1))[0],"abstain")
        self.assertEqual(local_proof(c,minimum_norm(c,2)),("proved",Q(3)))

import unittest
from fractions import Fraction as Q
from algebra_integer import integer_solve


class FractionFree(unittest.TestCase):
    def test_pivoted_algebra_with_distinct_denominators(self):
        sys=[({0:Q(1,6),1:Q(1,3)},Q(5,6)),({0:Q(1,2),1:Q(1,8)},Q(13,8))]
        for m in ("fixed","markowitz"):
            x=integer_solve(2,sys,{0:1,1:1},mode=m)
            self.assertEqual(x.claim.answer,Q(4))

    def test_contradiction_and_free_variable(self):
        self.assertEqual(integer_solve(3,[({1:3},1),({1:3},2)],{0:1}).claim.status,"inconsistent")
        self.assertEqual(integer_solve(3,[({1:3},1)],{0:1}).claim.status,"underdetermined")

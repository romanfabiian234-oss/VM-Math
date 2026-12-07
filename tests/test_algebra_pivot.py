import unittest
from fractions import Fraction as Q
from algebra_pivot import solve_pivot


class Pivot(unittest.TestCase):
    def test_dynamic_variable_order_has_valid_extending_witnesses(self):
        for p in ("fixed","markowitz","lookahead","tallest"):
            a=solve_pivot(5,[({0:2,2:1},7),({1:1,3:-1},3),({3:1,4:1},9)],
                          {0:1,2:Q(1,2)},mode=p)
            self.assertEqual((a.claim.status,a.claim.answer),("proved",Q(7,2)))

    def test_zero_row_contradiction_in_any_order(self):
        r=(({},1),({0:2},9))
        self.assertEqual(solve_pivot(1,r,{0:1},mode="lookahead").claim.status,"inconsistent")

    def test_structural_heuristic_does_not_remove_feasible_columns(self):
        a=solve_pivot(3,[({0:2,1:-2},4),({1:3,2:1},7),({0:4,2:-1},11)],
                      {0:1},mode="structure")
        self.assertEqual(a.claim.status,"proved")

import unittest
from fractions import Fraction as Q
from algebra_leaf import lifted
from linear_goal import verify


class LeafAlgebra(unittest.TestCase):
    def test_relevant_goal_keeps_its_private_variable(self):
        data=[({0:1},4),({0:1,1:2},7),({1:1,2:1},10)]
        goal={1:1}
        out,kept,removed=lifted(3,data,goal)
        self.assertEqual((out.answer,kept,removed),(Q(3,2),2,1))
        self.assertTrue(verify(3,data,goal,out))

    def test_pruning_does_not_mask_contradiction(self):
        data=[({0:1},4),({1:2},7),({1:1},10),({2:1,0:1},9)]
        out,kept,removed=lifted(3,data,{0:1})
        self.assertEqual(out.status,"inconsistent")
        self.assertTrue(verify(3,data,{0:1},out))

import unittest
from fractions import Fraction

from screen_sibling_goals import screen


def leaf(i):
    return ("number",(i,))


class SiblingGoalScreenTest(unittest.TestCase):
    def test_distinct_supported_siblings(self):
        a=("operator",0,leaf(0),leaf(1))
        b=("operator",2,leaf(2),leaf(3))
        q=tuple(map(Fraction,(6,9,7,2)))
        why,result=screen(("operator",0,a,b),q)
        self.assertEqual((why,result["answers"],result["actions"]),("candidate",[15,14],[1,1]))

    def test_avoids_confusable_goals(self):
        a=("operator",0,leaf(0),leaf(1))
        b=("operator",2,leaf(0),leaf(2))
        q=tuple(map(Fraction,(6,9,7,2)))
        self.assertEqual(screen(("operator",0,a,b),q)[0],"ambiguous_or_overlapping_source_operands")
        self.assertEqual(screen(("operator",0,a,leaf(2)),q)[0],"not_two_calculated_siblings")
        c=("operator",1,leaf(2),leaf(3))
        q=tuple(map(Fraction,(6,9,17,2)))
        self.assertEqual(screen(("operator",0,a,c),q)[0],"indistinguishable_numeric_targets")

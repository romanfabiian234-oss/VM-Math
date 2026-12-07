import unittest
from fractions import Fraction as Q
from svamp_query import Program, candidates, pick

class QueryProbeTest(unittest.TestCase):
    def test_goal_changes_calculation(self):
        body="Ivo has 4 pears. Bea has 9 pears."
        self.assertEqual(pick(body,"How many pears do they have in total?"),13)
        self.assertEqual(pick(body,"How many more pears does Bea have?"),5)

    def test_bounded_candidates(self):
        self.assertEqual(len(list(candidates(5))),110)
        self.assertIsNone(pick("A shelf has 3 lamps.","How many lamps?"))

    def test_exact_noninteger(self):
        self.assertEqual(Program("div",(0,1)).evaluate([Q(3),Q(7)]),Q(3,7))

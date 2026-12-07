import unittest

from ledger_bounds import infer
from ledger_bounds_probe import brute, panels


class LedgerBoundsTest(unittest.TestCase):
    def test_forward_brute_crosscheck(self):
        for family in ('affine','parity','mixed'):
            for pairs,obs,base in panels(1917103,family,95):
                self.assertEqual(infer(pairs,obs,base=base).values,brute(pairs,obs,base))

    def test_same_observed_total_can_leave_answer_ambiguous(self):
        out=infer(((3,2),(3,-2)),3,base=10)
        self.assertEqual((out.status,out.values),('ambiguous',(8,12)))

    def test_impossible_observation_is_not_uniqueness(self):
        self.assertEqual(infer(((4,0),(6,0)),5).status,'inconsistent')
        self.assertEqual(infer((),0,base=7).values,(7,7))

    def test_budget_falls_back_without_an_answer(self):
        self.assertEqual(infer(((1,3),)*14,6,budget=2).status,'unresolved')
        self.assertIsNone(infer(((1,3),)*14,6,budget=2).values)

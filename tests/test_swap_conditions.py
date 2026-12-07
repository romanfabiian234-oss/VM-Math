import unittest
from swap_conditions import ConditionalAction as Move, conditional_origins
from swap_conditions_probe import worlds, panel


class SwapConditionsTest(unittest.TestCase):
    def test_forward_oracle_and_small_frontier(self):
        for n, ops, target in panel(90017, 230, 'mixed'):
            truth = worlds(n, ops, target)
            self.assertEqual(conditional_origins(n, ops, target).candidates, truth)
            self.assertLessEqual(truth, conditional_origins(n, ops, target, limit=1).candidates)

    def test_same_condition_distinct_from_independent(self):
        self.assertEqual(conditional_origins(3, (Move(0,1,'p'),Move(1,0,'p')), 0).determined, 0)
        self.assertIsNone(conditional_origins(3, (Move(0,1,'p'),Move(1,0,'q')), 0).determined)

    def test_invalid_limits_and_condition(self):
        with self.assertRaises(ValueError):
            conditional_origins(2, (), 0, limit=True)
        with self.assertRaises(ValueError):
            conditional_origins(2, (Move(0,1,' '),), 0)

    def test_signed_condition_opposite_is_exactly_one_swap(self):
        from swap_conditions import Literal
        ops = (Move(0,1,Literal('p',False)), Move(0,1,Literal('p')))
        got = conditional_origins(3, ops, 0)
        self.assertEqual(got.determined, 1)
        approximate = conditional_origins(3, ops, 0, limit=1)
        self.assertFalse(approximate.exact)
        self.assertEqual(approximate.candidates, {0,1})

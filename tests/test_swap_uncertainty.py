import unittest

from swap_uncertainty import Action, origins
from swap_uncertainty_probe import oracle, panel


class SwapUncertaintyTest(unittest.TestCase):
    def test_oracle_crosscheck(self):
        for seed in (484653, 930182, 601381):
            for n, seq, target in panel(seed, 'mixed', 45):
                self.assertEqual(origins(n, seq, target), oracle(n, seq, target))

    def test_independent_repeats_do_not_cancel(self):
        seq = (Action(1, 0, None), Action(0, 1, None))
        self.assertEqual(origins(2, seq, 0), {0, 1})

    def test_known_trail_and_empty_stream(self):
        self.assertEqual(origins(4, (Action(1, 2, None), Action(1, 0, True)), 0), {1, 2})
        self.assertEqual(origins(1, (), 0), {0})

    def test_invalid_actions_are_not_noops(self):
        for seq in ((Action(0, 2, 1),), (Action(2, 2, False),), (Action(0, 4, None),)):
            with self.assertRaises(ValueError):
                origins(4, seq, 0)

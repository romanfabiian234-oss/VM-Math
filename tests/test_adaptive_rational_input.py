from pathlib import Path
import unittest

from adaptive_rational_input import solve_width
from audit_adaptive_rational_input import actual,load_stack

STACK=Path(__file__).resolve().parents[1]/"checkpoints"


class AdaptiveRationalInputTest(unittest.TestCase):
    def test_retry_preserves_solution_and_never_widens_literal_domain(self):
        f=load_stack(STACK,37)
        got=solve_width("x / 3 / 2 = 32768 / 32767",*f)
        self.assertEqual(got["attempts"],((16,"terminal",-3),(20,"terminal",0)))
        self.assertEqual(actual(got)[4][0].numerator,196608)
        no=solve_width("x = 65536",*f)
        self.assertEqual((no["status"],no["attempts"]),("literal_bound",()))

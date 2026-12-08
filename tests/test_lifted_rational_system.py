from fractions import Fraction as F
from pathlib import Path
import unittest

from audit_adaptive_system_width import packed,stack
from lifted_rational_system import solve_lifted
from train_discrete_linear_system import normalized

STACK=Path(__file__).resolve().parents[1]/"checkpoints"


class LiftedRationalSystemTest(unittest.TestCase):
    def test_lift_overflow_preserves_the_original_rational_answer(self):
        q=(F(1,3301),F(1,3331),F(3,3301),F(1,3301),F(-1,3331),F(3,3301))
        z=solve_lifted(*packed(q),*stack(37,STACK))
        self.assertEqual(z["branch"],"lift_overflow_original")
        self.assertEqual(normalized(z["result"])[5],(3,0))

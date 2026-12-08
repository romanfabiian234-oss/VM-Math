from pathlib import Path
import unittest

from adaptive_system_width import adaptive,pad
from audit_adaptive_system_width import packed,stack
from fused_learned_system import fused_minors
from normalized_learned_system import solve_normalized
from train_discrete_linear_system import normalized

STACK=Path(__file__).resolve().parents[1]/"checkpoints"


class SystemWidthCandidatesTest(unittest.TestCase):
    def test_normalization_verifies_both_rows_and_fusion_saves_cancellation(self):
        from fractions import Fraction
        q=lambda v:tuple(Fraction(x) for x in v)
        p=stack(37,STACK)
        raw=packed(q((1000,1000,5000,1000,-1000,1000)))
        original=adaptive(*raw,*p)
        normalized_system=solve_normalized(*raw,*p)
        self.assertEqual(normalized(original["result"])[5],(3,2))
        self.assertEqual(normalized(original["result"])[5],normalized(normalized_system["result"])[5])
        self.assertEqual(len(normalized_system["attempts"]),1)
        self.assertEqual(len(original["attempts"]),2)
        v=packed(q((52000,51999,2,51999,51998,2)))
        self.assertEqual(normalized(fused_minors(*v,*p))[5],(2,-2))
        self.assertEqual(normalized(adaptive(*v,*p)["result"])[1],"overflow")

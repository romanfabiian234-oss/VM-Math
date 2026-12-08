from pathlib import Path
from unittest.mock import patch
import unittest

from audit_adaptive_rational_input import actual,load_stack
from learned_unary_rational import solve_signed
from portable_optimizer import public_model
from train_unary_rational import SignRole

STACK=Path(__file__).resolve().parents[1]/"checkpoints"


class LearnedUnaryRationalTest(unittest.TestCase):
    def test_scope_changes_the_answer_and_refuses_malformed(self):
        p,*args=load_stack(STACK,37)
        m=SignRole().eval()
        m.load_state_dict(public_model(STACK/"neural-unary-rational-v1-37-step400.npz")[0])
        q=m.compiled()
        with patch("train_unary_rational.oracle",side_effect=AssertionError("offline only")):
            a=solve_signed("-(x+2)=5",p,q,*args)
            b=solve_signed("-x+2=5",p,q,*args)
            no=solve_signed("x=(--)",p,q,*args)
        self.assertEqual(actual(a)[4],(-7,))
        self.assertEqual(actual(b)[4],(-3,))
        self.assertEqual((no["stage"],no["status"]),("right","role"))

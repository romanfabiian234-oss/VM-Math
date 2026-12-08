from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch
import unittest

from audit_adaptive_rational_input import load_stack
from learned_gauss_three import gauss
from portable_optimizer import public_model
from train_gauss_three import GaussGates,arrs,observed

STACK=Path(__file__).resolve().parents[1]/"checkpoints"


class LearnedGaussThreeTest(unittest.TestCase):
    def test_unique_and_rank_two_without_reference(self):
        _,b,ar,*_=load_stack(STACK,37)
        m=GaussGates().eval()
        m.load_state_dict(public_model(STACK/"neural-gauss-three-v1-first-37-step520.npz")[0])
        def solve(q):
            t=tuple(tuple(map(F,r)) for r in q)
            return observed(gauss(*arrs(t,8),b,ar,*m.compiled()))
        with patch("train_gauss_three.key",side_effect=AssertionError("offline only")):
            x=solve(((1,1,1,6),(1,-1,0,-1),(0,1,-1,-1)))
            y=solve(((1,0,0,1),(0,1,0,2),(0,0,0,0)))
        self.assertEqual(x[0],0);self.assertEqual(tuple(z[3] for z in x[4]),(1,2,3))
        self.assertEqual(y[0],3)

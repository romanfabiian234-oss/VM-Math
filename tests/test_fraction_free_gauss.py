from fractions import Fraction as F
from pathlib import Path
import unittest

from audit_adaptive_rational_input import load_stack
from fraction_free_gauss import fraction_free
from learned_gauss_three import gauss
from portable_optimizer import public_model
from train_gauss_three import GaussGates,arrs,observed

STACK=Path(__file__).resolve().parents[1]/"checkpoints"


class FractionFreeGaussTest(unittest.TestCase):
    def test_verified_row_division_removes_narrow_overflow(self):
        _,b,ar,*_=load_stack(STACK,37)
        m=GaussGates().eval()
        m.load_state_dict(public_model(STACK/"neural-gauss-three-v1-unit_first-37-step520.npz")[0])
        q=tuple(tuple(map(F,k)) for k in ((5,-14,6,11),(7,-5,8,15),(-9,13,8,-1)))
        a=(*arrs(q,8),b,ar,*m.compiled())
        self.assertEqual(gauss(*a)["status"],"overflow")
        r=fraction_free(*a)
        self.assertEqual(r["trace"]["status"],0)
        self.assertEqual(tuple(z[3] for z in observed(r["trace"])[4]),(1,0,1))

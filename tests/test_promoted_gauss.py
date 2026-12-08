from fractions import Fraction as F
from pathlib import Path
import unittest

from audit_adaptive_rational_input import load_stack
from audit_fraction_free_gauss import actual
from fraction_free_gauss import fraction_free
from portable_optimizer import public_model
from train_gauss_three import GaussGates,arrs

STACK=Path(__file__).resolve().parents[1]/"checkpoints"


class PromotedGaussTest(unittest.TestCase):
    def test_keeps_prior_rows_when_new_width_is_needed(self):
        _,b,ar,*_=load_stack(STACK,37)
        m=GaussGates().eval()
        m.load_state_dict(public_model(STACK/"neural-gauss-three-v1-unit_first-37-step520.npz")[0])
        p=(b,ar,*m.compiled())
        q=tuple(tuple(map(F,z)) for z in ((1,-19,0,0),(0,1,-19,0),(0,0,1,19)))
        y=fraction_free(*arrs(q,8),*p,promote_to=16)
        fixed=fraction_free(*arrs(q,16),*p)
        self.assertEqual(actual(y),actual(fixed))
        self.assertEqual(len(y["trace"]["promotions"]),1)
        self.assertEqual(y["trace"]["status"],0)

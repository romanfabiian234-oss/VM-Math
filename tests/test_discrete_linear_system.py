from fractions import Fraction as F
from pathlib import Path
import unittest
from unittest.mock import patch

from audit_adaptive_rational_input import load_stack
from discrete_linear_system import jvp
from portable_optimizer import public_model
from train_discrete_linear_system import SystemGates,normalized
from train_signed_register_route import arrays

STACK=Path(__file__).resolve().parents[1]/"checkpoints"


class NeuralSystemTest(unittest.TestCase):
    def test_rank_has_distinct_certified_branches(self):
        _,t,a,*_=load_stack(STACK,37)
        m=SystemGates().eval()
        m.load_state_dict(public_model(STACK/"neural-discrete-system-v1-37-step420.npz")[0])

        def solve(seq):
            x,n,d,_=arrays(16,[(tuple((int(i<0),abs(i),1) for i in seq),())])
            with patch("train_discrete_linear_system.source",side_effect=AssertionError("offline only")):
                return normalized(jvp(x[0],n[0],d[0],t,a,*m.compiled()))
        self.assertEqual(solve((1,1,5,1,-1,1))[5],(F(3),F(2)))
        self.assertEqual(solve((1,1,5,2,2,10))[4:6],(0,(F(1),F(5))))
        self.assertEqual(solve((1,1,5,2,2,9))[1],1)
        self.assertEqual(solve((0,0,0,0,0,0))[1],3)

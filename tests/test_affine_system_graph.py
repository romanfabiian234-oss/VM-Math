from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch
import unittest

from affine_system_graph import system_graph
from audit_adaptive_rational_input import load_stack
from audit_affine_system_graph import enc,real,terms
from experimental_rational_system import demo
from portable_optimizer import public_model
from train_discrete_linear_system import SystemGates

STACK=Path(__file__).resolve().parents[1]/"checkpoints"


class SystemGraphTest(unittest.TestCase):
    def test_four_graphs_to_two_variable_certificate(self):
        _,b,a,g,*_=load_stack(STACK,37)
        m=SystemGates().eval()
        m.load_state_dict(public_model(STACK/"neural-discrete-system-v1-37-step420.npz")[0])
        l=terms(F(1),F(1),F(0));r=terms(F(0),F(0),F(5))
        k=terms(F(1),F(-1),F(0));t=terms(F(0),F(0),F(1))
        with patch("audit_affine_system_graph.independent",side_effect=AssertionError("offline only")):
            v=real(system_graph(tuple(tuple(enc(s) for s in r) for r in ((l,r),(k,t))),b,a,g,*m.compiled()))
        cli=demo([[1,1,5],[1,-1,1]],37,STACK)
        self.assertEqual(v[4][5],(F(3),F(2)))
        self.assertEqual(cli["solution"],{"x":[3,1],"y":[2,1]})

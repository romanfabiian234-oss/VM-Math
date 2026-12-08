from pathlib import Path
import unittest

from experimental_three_variable_system import demo

STACK=Path(__file__).resolve().parents[1]/"checkpoints"


class RawThreeVariableInputTest(unittest.TestCase):
    def test_keeps_three_identity_addresses_through_learned_syntax(self):
        q=demo(["x+y+z=6","2(x-y)=-2","y-z=-1"],37,STACK)
        self.assertEqual(q["solution"],{"x":[1,1],"y":[2,1],"z":[3,1]})
        self.assertEqual(demo(["x(y+z)=6","x-y=-1","y-z=-1"],37,STACK)["status"],"nonlinear_product")

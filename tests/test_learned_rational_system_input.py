from pathlib import Path
import unittest

from experimental_rational_system import demo

STACK=Path(__file__).resolve().parents[1]/"checkpoints"


class LearnedSystemInputTest(unittest.TestCase):
    def test_shared_variables_and_explicit_boundary(self):
        def run(eq):
            return demo(eq,83,STACK,infix=True)
        self.assertEqual(run(["x+y=5","2(x-y)=2"])["solution"],{"x":[3,1],"y":[2,1]})
        self.assertEqual(run(["x+y=5","y-x=1"])["solution"],{"x":[2,1],"y":[3,1]})
        self.assertEqual(run(["x+y=5","xy=2"])["status"],"ambiguous_adjacency")
        self.assertEqual(run(["x(y+2)=5","y=2"])["status"],"nonlinear_product")

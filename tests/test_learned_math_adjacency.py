from pathlib import Path
import unittest

from experimental_rational_infix import demo

STACK=Path(__file__).resolve().parents[1]/"checkpoints"


class LearnedMathAdjacencyTest(unittest.TestCase):
    def test_opt_in_equivalence_and_ambiguity_refusal(self):
        z=demo("2(3z-1)=10",37,STACK,implicit=True)
        self.assertEqual((z["explicit_input"],z["solution"]),("2*(3*x-1)=10",[2,1]))
        self.assertEqual(demo("2/3x=5",37,STACK,implicit=True)["status"],"ambiguous_adjacency")
        self.assertEqual(demo("x=π",83,STACK,implicit=True)["status"],"token")
        self.assertNotEqual(demo("2(3x-1)=10",37,STACK)["status"],"unique")

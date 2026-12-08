from pathlib import Path
from unittest.mock import patch
import unittest

from experimental_rational_search import demo

ROOT=Path(__file__).resolve().parents[1]/"checkpoints"
W=ROOT/"neural-four-op-register-v1-37-step380.npz"


class RationalBidirectionalTest(unittest.TestCase):
    def test_real_two_and_three_search_without_reference_arithmetic(self):
        bad=AssertionError("must not call an oracle")
        with patch("train_rational_goal_proposal.oracle",side_effect=bad), \
             patch("train_four_op_register.Fraction",side_effect=bad):
            two=demo(ROOT,W,{"inputs":[[1,2],[2,3],[3,5]],"goal":[7,10]},2,16)
            three=demo(ROOT,W,{"inputs":[[8,5],[30,19],[-29,10]],"goal":[-130,841]},3,16)
        self.assertEqual((two["status"],len(two["program"]),two["attempted_instructions"]),("verified",2,38))
        self.assertEqual((three["status"],len(three["program"])),("verified",3))
        self.assertLessEqual(three["attempted_instructions"],363)

    def test_refuses_uncanonical_or_outside_shape(self):
        with self.assertRaisesRegex(ValueError,"reduced"):
            demo(ROOT,W,{"inputs":[[2,4],[2,3],[3,5]],"goal":[7,10]},2,16)
        bad=demo(ROOT,W,{"inputs":[[0,1],[2,3],[3,5]],"goal":[7,10]},3,16)
        self.assertEqual((bad["status"],bad["program"]),("outside_nonzero_scope",None))

from pathlib import Path
import unittest
from unittest.mock import patch

from experimental_signed_register import demo

ROOT=Path(__file__).resolve().parents[1]/"checkpoints"
W=ROOT/"neural-signed-register-v1-37-step360.npz"


class SignedRegisterTest(unittest.TestCase):
    def test_sign_changes_and_reuse_with_no_exact_oracle(self):
        p={"inputs":[[-1,2],[2,3],[1,6]],"instructions":[["add",0,1],["subtract",3,2],["subtract",4,1]]}
        with patch("train_signed_register_route.Fraction",side_effect=AssertionError("offline only")), \
             patch("train_discrete_rational.Fraction",side_effect=AssertionError("offline only")):
            x=demo(ROOT,W,p,8)
        self.assertEqual((x["status"],x["result"],x["completed_steps"]),("ok",[-2,3],3))

    def test_overflow_rejected_before_later_cancellation(self):
        p={"inputs":[[63,1],[1,1]],"instructions":[["add",0,1],["subtract",2,1]]}
        v=demo(ROOT,W,p,6)
        self.assertEqual((v["status"],v["first_invalid_step"],v["result"]),("register_overflow",0,None))

    def test_forward_ref_rejected_at_earliest_step(self):
        p={"inputs":[[2,1],[1,1]],"instructions":[["add",0,1],["subtract",3,1],["subtract",2,2]]}
        v=demo(ROOT,W,p,6)
        self.assertEqual((v["status"],v["first_invalid_step"],v["result"]),("invalid_reference_or_op",1,None))

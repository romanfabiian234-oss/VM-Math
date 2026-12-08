from pathlib import Path
import unittest
from unittest.mock import patch

from experimental_four_op_register import demo

ROOT=Path(__file__).resolve().parents[1]/"checkpoints"
W=ROOT/"neural-four-op-register-v1-37-step380.npz"


class FourOpRegisterTest(unittest.TestCase):
    def test_learned_sign_and_div_mul_reuse_without_oracle(self):
        v={"inputs":[[-2,3],[5,7],[0,1],[1,1]],
           "instructions":[["divide",0,1],["multiply",4,1],["add",5,0]]}
        with patch("train_four_op_register.Fraction",side_effect=AssertionError("offline oracle called")):
            z=demo(ROOT,W,v,8)
        self.assertEqual((z["status"],z["result"],z["completed_steps"]),("ok",[-4,3],3))

    def test_zero_division_and_overflow_leave_no_answer(self):
        q={"inputs":[[2,3],[0,1]],"instructions":[["divide",0,1],["multiply",2,1]]}
        a=demo(ROOT,W,q,8)
        self.assertEqual((a["status"],a["first_invalid_step"],a["result"]),("division_by_zero",0,None))
        q={"inputs":[[63,1],[3,1],[0,1]],"instructions":[["multiply",0,1],["multiply",3,2]]}
        a=demo(ROOT,W,q,6)
        self.assertEqual((a["status"],a["first_invalid_step"],a["result"]),("register_overflow",0,None))

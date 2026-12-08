import unittest
from fractions import Fraction
from unittest.mock import patch

from learned_fixedpoint_chain import decimal_step,format_operands,format_value,replay_decimal,representation
from train_constant_planner import CORE


class FixedPointExecutor(unittest.TestCase):
    def test_reference_format_preserves_alignment_and_domain(self):
        self.assertEqual(format_operands(0,"0.001","7.04"),((0,Fraction(1),Fraction(7040)),3))
        self.assertEqual(format_operands(2,"0.4","0.02"),((2,Fraction(4),Fraction(2)),3))
        self.assertIsNone(format_operands(1,"99999999","0.1"))
        self.assertIsNone(representation("-2.5"))
        self.assertEqual(format_value("240",3),"0.24")
        self.assertIsNone(format_value("1",6))

    def test_passthrough_is_neural_not_exact_oracle(self):
        with patch("learned_fixedpoint_chain.step_all",return_value=[Fraction(876)]) as model:
            self.assertEqual(decimal_step(None,None,[(0,"1.2","1.4")]),["87.6"])
            self.assertEqual(model.call_args.args[2],[(0,Fraction(12),Fraction(14))])

    def test_register_stores_formatted_prediction_then_next_learned_step(self):
        with patch("learned_fixedpoint_chain.decimal_step",side_effect=[["3.1"],["3.99"]]) as model:
            path=[[(0,0,1),(2,CORE,2),(4,0,0)]]
            self.assertEqual(replay_decimal(path,[("1","2.25","1.1")],CORE,None,None),[("finished","3.99")])
            self.assertEqual(model.call_args.args[2],[(2,"3.1","1.1")])


if __name__=="__main__":
    unittest.main()

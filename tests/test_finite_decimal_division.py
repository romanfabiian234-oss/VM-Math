import unittest
from unittest.mock import patch

import torch

from learned_finite_decimal_division import digits_at_common_scale,divide_many,format_digits


class FiniteDecimalTests(unittest.TestCase):
    def test_alignment_moves_the_point_without_solving(self):
        self.assertEqual(digits_at_common_scale("1.20","0.4"),(("12","4"),None))
        self.assertEqual(digits_at_common_scale("15","0.25"),(("1500","25"),None))
        self.assertEqual(digits_at_common_scale("100.0","10.00",integer_only=True),(("100","10"),None))
        self.assertEqual(digits_at_common_scale("100","10",integer_only=True),(("100","10"),None))
        self.assertEqual(digits_at_common_scale("15","0.25",integer_only=True),(None,"fractional_operand"))
        self.assertEqual(digits_at_common_scale("99999999","0.001"),(None,"aligned_domain"))
        self.assertEqual(digits_at_common_scale("20","00.000"),(None,"zero_divisor"))
        self.assertEqual(digits_at_common_scale("-20","2"),(None,"syntax_or_scale"))

    def test_prediction_is_not_replaced_by_arithmetic(self):
        # Deliberately return wrong digit sequence to show the adapter itself
        # does not recompute, correct, or replace any digit.
        with patch("learned_finite_decimal_division.run_digits") as runner:
            runner.return_value=(torch.tensor([[0,0,0,0,0,0,0,9,2,5,0],
                                               [0,0,0,0,0,0,0,2,0,0,0]]),
                                 torch.tensor([[0,0],[0,1]]),torch.tensor([True,True]))
            a,b=divide_many(None,None,[("1","2"),("2","1")],mode="decimal-tail")
            self.assertEqual(a,("finished","9.25"))
            self.assertEqual(b,("nonzero_neural_remainder",None))
            _,_,num,den=runner.call_args.args
            self.assertEqual(num[0].tolist(),[0,0,0,0,0,0,0,1,0,0,0])
            self.assertEqual(den[0].tolist(),[0,0,2])

    def test_output_decimal_format(self):
        self.assertEqual(format_digits([0,0,1,5,0,0],3),"1.5")
        self.assertEqual(format_digits([0,1,0],0),"10")


if __name__=="__main__":
    unittest.main()

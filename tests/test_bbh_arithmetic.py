from fractions import Fraction as Q
import unittest
from bbh_arithmetic import evaluate,expression,Unsupported

class BBHArithmeticTest(unittest.TestCase):
    def test_unary_and_precedence(self):
        self.assertEqual(evaluate("-(-2 + +4) * 3 + 8/4"),-4)
        self.assertEqual(evaluate("2+3*4",True),14)
        self.assertEqual(evaluate("2+3*4",False),20)
        self.assertEqual(evaluate(expression("What is 1 / 3 + 1 / 7 =")),Q(10,21))

    def test_reject_unsupported_shapes(self):
        for q in ("2(3+4)","1 2 + 3","2+*3","-(3+4","(1+2))","3+-"):
            with self.subTest(q=q),self.assertRaises(Unsupported):evaluate(q)

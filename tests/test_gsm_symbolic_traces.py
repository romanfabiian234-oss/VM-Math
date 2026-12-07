import unittest
from fractions import Fraction
from gsm_symbolic_traces import step


class FrozenTraceTest(unittest.TestCase):
    def test_exact_calculation_and_incorrect_annotated_value(self):
        self.assertEqual(step('Total: 10 / 4 + 0.1 = 2.5.'),(Fraction(13,5),Fraction(5,2)))
        self.assertEqual(step('Total: 10 / 4 + 0.1 = 2.6.'),(Fraction(13,5),Fraction(13,5)))

    def test_units_prose_multiple_equals_unsupported(self):
        for s in ('18 feet / 9 = 2 feet', 'Calculate: 1+2=3=4', '1/0 = 0',
                  '5^2 = 25','Without evidence calculate 1+1 = 2'):
            self.assertIsNone(step(s))

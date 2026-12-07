import unittest

from typed_equation_audit import verify


class TypedEquationTest(unittest.TestCase):
    def test_conversion_rate_and_currency(self):
        self.assertEqual(verify('Length: 192 inches / 12 inches/foot = 16 feet.'),'exact')
        self.assertEqual(verify('Length: 192 inches / 12 inches/foot = 12 feet.'),'numerical_mismatch')
        self.assertEqual(verify('Fraction: 2 feet / 24 inches * 100% = 100%.'),'exact')
        self.assertEqual(verify('Cost: $3.50 - 50 cents = 3 dollars.'),'exact')

    def test_noun_and_wrong_dimension_not_silently_removed(self):
        self.assertEqual(verify('1 foot + 2 hours = 3 feet'),'dimension')
        self.assertEqual(verify('1 foot * 2 feet = 2 feet'),'dimension')
        self.assertEqual(verify('2 rabbits + 1 rabbit = 3 rabbits'),'unsupported')
        self.assertEqual(verify('2 + 1 = 3'),'bare')

    def test_syntax_and_external_actions_are_never_evaluated(self):
        self.assertEqual(verify('4**2 feet = 16 feet'),'unsupported')
        self.assertEqual(verify('2 foot / 0 second = 3 foot'),'unsupported')

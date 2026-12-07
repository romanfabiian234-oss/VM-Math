from fractions import Fraction
import unittest

from expression_eval import Unsupported, cancellation, execute, parse


class ExpressionEvalTests(unittest.TestCase):
    def test_exact_literals_and_sign(self):
        solve=lambda text:execute(parse(text),Fraction)
        self.assertEqual(solve("What is the value of -(0.1+0.2) + 1/3?"),Fraction(1,30))
        self.assertEqual(solve("Calculate ((-4)/3)**-2."),Fraction(9,16))
        self.assertEqual(solve("Evaluate 2 - -3*4."),14)

    def test_rejects_unsupported_or_resource_heavy_forms(self):
        for s in ("f(2)","x+1", "1//3","1+8e9", "4**21","2**(1/3)",
                  "99999999999999999999999999", " "*400,"10**(10**20)"):
            with self.subTest(s=s), self.assertRaises(Unsupported):
                execute(parse(s),Fraction)
        with self.assertRaises(ZeroDivisionError):
            execute(parse("1/0"),Fraction)

    def test_reference_is_invariant_to_large_offsets(self):
        result=cancellation()
        self.assertEqual(result["fraction_correct"],80)
        self.assertLess(result["float_correct_tolerance"],80)

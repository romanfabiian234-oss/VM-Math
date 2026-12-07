from fractions import Fraction as Q
import unittest
from exact_units import solve,Unsupported

class UnitsTest(unittest.TestCase):
    def test_exact_money_and_rate(self):
        self.assertEqual(solve("a=2 dollar; b=50 cent; total a b in dollar"),Q(5,2))
        self.assertEqual(solve("a=2 dollar; b=3 minute; rate a b in cent/second"),Q(10,9))

    def test_refuse_bad_dimensions_and_meaning(self):
        for candidate in ("a=2 mile; b=50 hour; total a b in mile",
                          "a=2 mile; b=5 hour; rate a b in hour/mile",
                          "a=2 mile; b=5 hour; rate b b in ratio"):
            with self.subTest(candidate=candidate),self.assertRaises(Unsupported):
                solve(candidate)

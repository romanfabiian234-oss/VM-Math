from fractions import Fraction as Q
import unittest
from measurement_exact import solve,Unsupported

class MeasurementTest(unittest.TestCase):
    def test_decimal_fraction_and_suffix(self):
        self.assertEqual(solve("Convert 0.15km to centimeters."),15000)
        self.assertEqual(solve("How many minutes are there in 3/4 of a hour?"),45)
        self.assertEqual(solve("What is 0.5 milligrams in grams?"),Q(1,2000))

    def test_outside_dimensions_and_prose(self):
        for q in ("What is 5 days in months?","Convert 3kg to hours.","Convert 5km to dollars."):
            with self.subTest(q=q),self.assertRaises(Unsupported):solve(q)

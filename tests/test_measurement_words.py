from fractions import Fraction as Q
import unittest
from measurement_words import fraction,solve,Unsupported

class MeasurementWordTest(unittest.TestCase):
    def test_exact_words(self):
        self.assertEqual(fraction("twenty-three eighths"),Q(23,8))
        self.assertEqual(fraction("one-hundred-and-two quarters"),Q(51,2))
        self.assertEqual(solve("What is three quarters of a hour in minutes?",True),45)

    def test_reject_mixed_words(self):
        for t in ("one plus two thirds","two half","zero quarters","one eighth and one tenth"):
            with self.subTest(t=t),self.assertRaises(Unsupported):fraction(t)

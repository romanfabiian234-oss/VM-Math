import unittest
from fractions import Fraction as Q
from typed_linear import run


class TypedLinear(unittest.TestCase):
    def test_correct_conversion_with_distractor(self):
        s="""quantity red in g
quantity blue in kg
quantity wait in s
red + blue = 2 kg
wait = 1 min
find red + blue in g"""
        self.assertEqual(run(s).value,Q(2000))
        self.assertEqual(run(s.replace("in g","in kg")).value,Q(2))

    def test_mismatch_even_on_disconnected_row(self):
        s="""quantity parcel in g
quantity wait in s
parcel = 2 kg
wait = 3 kg
find parcel in g"""
        self.assertEqual(run(s).status,"unsupported")

    def test_well_typed_but_globally_impossible(self):
        s="""quantity parcel in g
quantity wait in s
parcel = 2 kg
wait = 120 s
wait = 3 min
find parcel in g"""
        self.assertEqual(run(s).status,"inconsistent")

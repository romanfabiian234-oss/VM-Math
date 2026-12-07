import unittest
from percent_scope import base


class PercentScope(unittest.TestCase):
    def test_only_second_stage(self):
        self.assertEqual(base("Following an initial 15 percent decrease came a rise of 30 percent, the base is the current level"),"current")
        self.assertEqual(base("After 15%, changed by 30%; the base is the current level"),"either")

    def test_untrusted_surface_forms(self):
        x="After 15%, changed by 30%, "
        for c in ('it is false that the base is the current level',
                  'someone said "the base is the current level"',
                  'the base is the current level and next they removed 10 percent',
                  'it was taken from the running subtotal'):
            self.assertEqual(base(x+c),"either")

    def test_original_reference(self):
        x="Fell by 23%, then grew by 10.2%, the reference was the opening amount."
        self.assertEqual(base(x),"initial")

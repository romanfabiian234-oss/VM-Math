import unittest
from event_presence import compile_case,possible


class Presence(unittest.TestCase):
    def base(self):
        return "Mira started with 6 grams. Tova started with 8 grams. "

    def check(self,text):
        return possible(*compile_case(self.base()+text,"What is the final amount for Mira in grams?"))

    def test_unknown_does_not_mean_denied(self):
        self.assertEqual(self.check("It is not known whether Mira gave Tova 2 grams.").values,(4,6))
        self.assertEqual(self.check("It was established that the following did not happen: Mira gave Tova 2 grams.").values,(6,))

    def test_equal_unknown_effect_and_count_prove_a_quantity(self):
        t="It is not known whether Mira gave Tova 2 grams. "
        a=self.check(2*t+"Exactly 1 of the unresolved occurrences happened.")
        self.assertEqual((a.status,a.values),("proved",(4,)))
        self.assertEqual(self.check(t+"Exactly 2 of the unresolved occurrences happened.").status,
                         "inconsistent")

from fractions import Fraction as Q
import unittest
from asdiv_candidates import literals,choices,number

class CandidateSpaceTest(unittest.TestCase):
    def test_composition_expands_reachable_values(self):
        a=literals("There were 3 lamps, then 4, then 10.","How many altogether?")
        self.assertNotIn(Q(17),{x.value for x in choices(a,1,False)})
        self.assertIn(Q(17),{x.value for x in choices(a,2,False)})

    def test_known_unit_filter_and_percent(self):
        a=literals("They paid 5 dollars, then walked 3 miles.","How far?")
        self.assertIn(Q(8),{x.value for x in choices(a,1,False)})
        self.assertNotIn(Q(8),{x.value for x in choices(a,1,True)})
        self.assertEqual(number("25%"),Q(1,4))

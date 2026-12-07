import unittest
from event_presence import compile_case,possible
from presence_bitset import packed


class Packed(unittest.TestCase):
    def test_aggregate_paths_without_losing_correlated_count(self):
        base="Mira started with 7 grams. Tova started with 6 grams. "
        step="It is not known whether Mira gave Tova 2 grams. "
        got=compile_case(base+step*2+"Exactly 1 of the unresolved occurrences happened.",
                         "What is the final amount for Mira in grams?")
        self.assertEqual(packed(*got).values,possible(*got).values)
        self.assertEqual(packed(*got).values,(5,))

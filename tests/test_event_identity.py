import unittest
from event_identity import unique_events


class Identity(unittest.TestCase):
    def test_identical_amount_distinct_occurrence(self):
        p="Mira started with 9 grams. Tova started with 9 grams. Event x1 was confirmed: Mira gave Tova 2 grams. "
        q="What is the final amount for Mira in grams?"
        a=unique_events(p+"Event x1 was confirmed: Mira gave Tova 2 grams.",q)
        b=unique_events(p+"Event x2 was confirmed: Mira gave Tova 2 grams.",q)
        self.assertEqual((a.values,b.values),((7,),(5,)))
        self.assertEqual(a.repeated,1)

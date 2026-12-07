import unittest
from narrative_revisions import snapshot


class TwoClocks(unittest.TestCase):
    def test_same_event_time_different_available_evidence(self):
        s=("Recorded day 0, entry a1 reports day 0: Mira started with 8 grams."
           " Recorded day 6, entry a2 reports day 1: Mira received 3 grams."
           " Recorded day 7, entry a2 was voided.")
        a="How much did Mira have in grams by event day 1 using records through day {}?"
        self.assertEqual([snapshot(s,a.format(i)).amount for i in (5,6,7)],[8,11,8])

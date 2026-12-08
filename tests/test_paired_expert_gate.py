import unittest
import numpy as np
from audit_paired_expert_gate import features


class GateFeatureTests(unittest.TestCase):
    def test_magnitude_and_gold_not_part_of_router_input(self):
        x=[{"question":"Ali bought 3 boxes at 60 dollars.","answer":"#### 180"}]
        y=[{"question":"Ali bought 320 boxes at 9 dollars.","answer":"#### 2880"}]
        self.assertTrue(np.array_equal(features(x),features(y)))
        z=[{"question":"How many square feet fit inside the garden?"}]
        self.assertFalse(np.array_equal(features(x),features(z)))

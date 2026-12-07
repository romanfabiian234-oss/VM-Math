import unittest
import numpy as np
from temporal_composition import interval,split,feat

class TemporalCompositionTest(unittest.TestCase):
    def test_same_words_can_have_opposite_feasibility(self):
        a="strictly later than Event0 ; strictly before Event1"
        b="strictly later than Event1 ; strictly before Event0"
        self.assertTrue(np.array_equal(feat(a),feat(b)))
        self.assertNotEqual(split(a),split(b))
        self.assertEqual(interval(2,((0,1),(1,0))),1)
        self.assertEqual(interval(2,((1,1),(0,0))),-1)

    def test_viability_is_not_uniqueness(self):
        self.assertEqual(interval(4,((1,1),(3,0))),-2)
        self.assertEqual(interval(4,((1,1),(2,0))),2)
        with self.assertRaises(ValueError):interval(4,((4,0),))
